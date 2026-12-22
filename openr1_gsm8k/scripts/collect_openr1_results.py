#!/usr/bin/env python3
"""Study E: harvest every metric produced by the pass@100 probe into results/.

Emits tidy CSVs plus one plot per metric per k-level. Nothing here recomputes
science -- it reads the artifacts the pipeline already wrote and reshapes them:

  probe summaries   $ROOT/eval/openr1/passk/{p00,<arm>-pNN}.json
  raw completions   ...json.completions.jsonl.gz     (one row per sample)
  dose -> tokens    logs/openr1/dose_map-<arm>.json  (written by phase 3)
  SFT curve         logs/openr1/sft-<arm>.log        (HF trainer dicts)
  probe throughput  logs/openr1/passk-<arm>-<tag>.log

Run with the BASE interpreter, not sft2rl-rl -- matplotlib lives in base, and
everything this reads is stdlib + json:

    python3 scripts/collect_openr1_results.py --arms bs128head bs128

Doses still in flight are skipped with a warning rather than failing the run, so
this is safe to call while a lane is generating.
"""

from __future__ import annotations

import argparse
import ast
import csv
import glob
import gzip
import json
import math
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = "/external2/alfred/sft2rl-transition-signal"
DOSES = ["p00", "p20", "p40", "p60", "p80", "p100"]

# Scalars carried straight across from the summary JSON. Anything in the JSON that
# is not listed here and is a bare number still gets picked up (see EXTRA below);
# this list fixes the column ORDER -- and order is load-bearing for the plot dedup
# below, which keeps the FIRST of a set of identical columns. Preferred names go
# first: grad_available_frac (SIGNAL) before its learnable_band_frac alias,
# mean_follow before prompt_pass_rate.
SCALARS = [
    "mean_follow", "prompt_pass_rate", "grad_available_frac", "learnable_band_frac",
    "mean_reward_std", "terminated_frac", "first_gen_nll",
    "first_gen_nll_token_weighted", "first_gen_ppl", "first_gen_nll_n_prompts",
    "first_gen_mean_len", "n_prompts", "n_samples_each", "max_tokens",
    "max_prompt_tokens", "n_dropped_long_prompts",
]
BY_K_METRICS = ["pass_at_k", "grad_available_frac", "learnable_band_frac", "mean_reward_std"]

# Plot subtitles. grad_available_frac is the SIGNAL metric; spell out the closed form so
# a reader does not have to go find group_metrics() to know which estimator produced it.
# learnable_band_frac is the SAME accumulator (binary reward => "std>0" and "0<pass<1" are
# the same event), kept only because prior studies reported that name.
METRIC_NOTE = {
    "grad_available_frac": "SIGNAL@k = 1 - C(n-c,k)/C(n,k) - C(c,k)/C(n,k)   "
                           "(exact; the plug-in 1-p^k-(1-p)^k is biased low)",
    "learnable_band_frac": "identical to grad_available_frac for a binary reward",
    "mean_reward_std": "E[sqrt((J/k)(1-J/k))], J ~ Hypergeom(n, c, k)",
    "pass_at_k": "1 - C(n-c,k)/C(n,k)   (Chen et al. 2021)",
}


# ---------------------------------------------------------------- loading

def summary_path(passk_dir: str, arm: str, dose: str) -> str:
    # p00 is the raw base model: arm-independent, merged once, shared by every arm.
    return os.path.join(passk_dir, "p00.json" if dose == "p00" else f"{arm}-{dose}.json")


def load_dose_map(arm: str) -> dict:
    p = os.path.join(REPO, "logs", "openr1", f"dose_map-{arm}.json")
    if not os.path.exists(p):
        return {}
    return json.load(open(p)).get("picks", {})


def load_summaries(passk_dir: str, arms: list[str]) -> list[dict]:
    """One record per (arm, dose) that has a finished summary JSON."""
    out = []
    for arm in arms:
        dmap = load_dose_map(arm)
        for dose in DOSES:
            p = summary_path(passk_dir, arm, dose)
            if not os.path.exists(p):
                print(f"  [skip] {arm}/{dose}: no {os.path.basename(p)} (still running?)")
                continue
            d = json.load(open(p))
            d["_arm"], d["_dose"] = arm, dose
            d["_dose_pct"] = int(dose[1:])
            info = dmap.get(dose, {})
            d["_tokens_seen"] = info.get("tokens")
            d["_actual_pct"] = info.get("actual_pct")
            d["_step"] = info.get("step")
            d["_path"] = p
            out.append(d)
    return out


# ---------------------------------------------------------------- CSV writers

def write_csv(path: str, rows: list[dict], fields: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {os.path.relpath(path, REPO)}  ({len(rows)} rows)")


def emit_scalars(outdir: str, S: list[dict]) -> None:
    # Union of every bare-number/string field, so a metric added to the probe later
    # shows up here without editing this script.
    extra = sorted({
        k for d in S for k, v in d.items()
        if not k.startswith("_") and k not in SCALARS
        and isinstance(v, (int, float, str)) and not isinstance(v, bool)
    })
    fields = ["arm", "dose", "dose_pct", "actual_pct", "tokens_seen", "step"] + SCALARS + extra
    rows = []
    for d in S:
        r = {"arm": d["_arm"], "dose": d["_dose"], "dose_pct": d["_dose_pct"],
             "actual_pct": d["_actual_pct"], "tokens_seen": d["_tokens_seen"],
             "step": d["_step"]}
        for k in SCALARS + extra:
            r[k] = d.get(k)
        rows.append(r)
    write_csv(os.path.join(outdir, "passk_scalars.csv"), rows, fields)


def emit_by_k(outdir: str, S: list[dict]) -> list[int]:
    """Wide (one row per arm/dose/k) + long (one row per metric) k-resolved tables."""
    ks = sorted({int(k) for d in S for k in d.get("by_k", {})})
    wide, long = [], []
    for d in S:
        for k in ks:
            bk = d.get("by_k", {}).get(str(k))
            if bk is None:
                continue
            base = {"arm": d["_arm"], "dose": d["_dose"], "dose_pct": d["_dose_pct"],
                    "tokens_seen": d["_tokens_seen"], "k": k}
            # pass_at_k lives in its own dict at top level; by_k carries the rest.
            vals = dict(bk)
            vals["pass_at_k"] = d.get("pass_at_k", {}).get(str(k), bk.get("pass_at_k"))
            wide.append({**base, **{m: vals.get(m) for m in BY_K_METRICS}})
            for m in BY_K_METRICS:
                if vals.get(m) is not None:
                    long.append({**base, "metric": m, "value": vals[m]})
    write_csv(os.path.join(outdir, "passk_by_k.csv"), wide,
              ["arm", "dose", "dose_pct", "tokens_seen", "k"] + BY_K_METRICS)
    write_csv(os.path.join(outdir, "passk_by_k_long.csv"), long,
              ["arm", "dose", "dose_pct", "tokens_seen", "k", "metric", "value"])
    return ks


def emit_per_prompt(outdir: str, S: list[dict]) -> None:
    rows = []
    for d in S:
        cc = d.get("correct_counts") or []
        hist = d.get("prompt_pass_hist") or []
        n = d.get("n_samples_each") or 100
        for i, c in enumerate(cc):
            rows.append({"arm": d["_arm"], "dose": d["_dose"], "prompt_idx": i,
                         "correct_count": c, "n_samples": n,
                         "pass_rate": hist[i] if i < len(hist) else (c / n if n else None)})
    write_csv(os.path.join(outdir, "passk_per_prompt.csv"), rows,
              ["arm", "dose", "prompt_idx", "correct_count", "n_samples", "pass_rate"])


# ---------------------------------------------------------------- completions

def _quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def emit_completions(outdir: str, S: list[dict], bin_width: int = 512) -> None:
    """Per-finish-reason stats from the raw sample dumps.

    This is the ONLY place the stopped-vs-capped split is visible: the summary
    JSON collapses it into terminated_frac, which hides that the two populations
    score an order of magnitude apart.
    """
    stats, hist, textrows = [], [], []
    for d in S:
        f = d.get("completions_file") or (d["_path"] + ".completions.jsonl.gz")
        if not os.path.exists(f):
            print(f"  [skip] {d['_arm']}/{d['_dose']}: no completions dump")
            continue
        buckets: dict[str, dict] = {}
        text_seen: dict[str, dict] = {}
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if "_meta" in r:
                    continue
                fin = r.get("finish_reason") or "unknown"
                b = buckets.setdefault(fin, {"n": 0, "score": 0.0, "lens": []})
                b["n"] += 1
                b["score"] += r.get("score") or 0.0
                b["lens"].append(r.get("n_tokens") or 0)
                t = r.get("text")
                if t:  # text is kept for only a couple of samples per prompt
                    ts = text_seen.setdefault(fin, {"n": 0, "boxed": 0, "closed": 0,
                                                    "think_open": 0})
                    ts["n"] += 1
                    ts["boxed"] += "\\boxed" in t
                    ts["closed"] += "</think>" in t
                    ts["think_open"] += t.lstrip().startswith("<think>")
        total = sum(b["n"] for b in buckets.values())
        for fin, b in sorted(buckets.items()):
            L = sorted(b["lens"])
            stats.append({
                "arm": d["_arm"], "dose": d["_dose"], "dose_pct": d["_dose_pct"],
                "finish_reason": fin, "n": b["n"], "frac": b["n"] / total if total else None,
                "mean_score": b["score"] / b["n"] if b["n"] else None,
                "mean_tokens": sum(L) / len(L) if L else None,
                "p10_tokens": _quantile(L, 0.10), "median_tokens": _quantile(L, 0.50),
                "p90_tokens": _quantile(L, 0.90),
                "min_tokens": L[0] if L else None, "max_tokens": L[-1] if L else None,
            })
            counts: dict[int, int] = {}
            for v in L:
                counts[v // bin_width] = counts.get(v // bin_width, 0) + 1
            for bi in sorted(counts):
                hist.append({"arm": d["_arm"], "dose": d["_dose"], "finish_reason": fin,
                             "bin_lo": bi * bin_width, "bin_hi": (bi + 1) * bin_width,
                             "count": counts[bi]})
        for fin, ts in sorted(text_seen.items()):
            textrows.append({
                "arm": d["_arm"], "dose": d["_dose"], "finish_reason": fin,
                "n_with_text": ts["n"],
                "frac_boxed": ts["boxed"] / ts["n"], "frac_closed_think": ts["closed"] / ts["n"],
                "frac_opens_think": ts["think_open"] / ts["n"],
            })
    write_csv(os.path.join(outdir, "completions_by_finish.csv"), stats,
              ["arm", "dose", "dose_pct", "finish_reason", "n", "frac", "mean_score",
               "mean_tokens", "p10_tokens", "median_tokens", "p90_tokens",
               "min_tokens", "max_tokens"])
    write_csv(os.path.join(outdir, "completions_length_hist.csv"), hist,
              ["arm", "dose", "finish_reason", "bin_lo", "bin_hi", "count"])
    write_csv(os.path.join(outdir, "completions_structure.csv"), textrows,
              ["arm", "dose", "finish_reason", "n_with_text", "frac_boxed",
               "frac_closed_think", "frac_opens_think"])


# ---------------------------------------------------------------- logs

SFT_CURVE_FIELDS = ["arm", "step", "epoch", "tokens_seen", "loss", "grad_norm",
                    "learning_rate", "val_math_loss", "val_overall_loss", "train_loss",
                    "val_math_runtime", "val_math_samples_per_second",
                    "val_math_steps_per_second", "train_runtime",
                    "train_samples_per_second", "train_steps_per_second", "total_flos"]


def emit_sft_curve(outdir: str, arms: list[str]) -> None:
    """SFT train + validation curves.

    Source of truth is trainer_state.json, NOT the log: it carries the full
    log_history including the 22 token-interval val_math_loss / val_overall_loss
    evaluations, which never appear as parseable dicts in the text log. The log
    regex stays only as a fallback for a run whose state file is missing.
    """
    rows, finals = [], []
    for arm in arms:
        rundir = os.path.join(ROOT, "runs-openr1", arm)
        state = os.path.join(rundir, "trainer_state.json")
        if os.path.exists(state):
            for e in json.load(open(state)).get("log_history", []):
                rows.append({"arm": arm, **{k: e.get(k) for k in SFT_CURVE_FIELDS[1:]}})
        else:
            p = os.path.join(REPO, "logs", "openr1", f"sft-{arm}.log")
            if not os.path.exists(p):
                continue
            print(f"  [warn] {arm}: no trainer_state.json, falling back to log regex")
            for m in re.finditer(r"\{'loss'.*?\}", open(p, errors="replace").read()):
                try:
                    d = ast.literal_eval(m.group(0))
                except (ValueError, SyntaxError):
                    continue
                rows.append({"arm": arm, **{k: d.get(k) for k in SFT_CURVE_FIELDS[1:]}})

        fm = os.path.join(rundir, "final_metrics.json")
        if os.path.exists(fm):
            d = json.load(open(fm))
            finals.append({"arm": arm, "tokens_seen": d.get("tokens_seen"),
                           **(d.get("metrics") or {})})

    rows.sort(key=lambda r: (r["arm"], r.get("step") or 0))
    write_csv(os.path.join(outdir, "sft_curve.csv"), rows, SFT_CURVE_FIELDS)
    if finals:
        keys = ["arm", "tokens_seen"] + sorted({k for f in finals
                                                for k in f if k not in ("arm", "tokens_seen")})
        write_csv(os.path.join(outdir, "sft_final.csv"), finals, keys)


# One tqdm frame per line once carriage returns are split; the bar re-prints its
# final "100%" frame more than once, so match per line and keep the last per dose.
_BAR = re.compile(r"Processed prompts:\s*100%.*?\[(\d+):(\d\d):(\d\d)<.*?([\d.]+)s/it.*?"
                  r"input:\s*([\d.]+) toks/s, output:\s*([\d.]+) toks/s")
_START = re.compile(r"\[([0-9T:Z-]+)\]\s+(p\d{2,3})\s+start\b")
_DONE = re.compile(r"\[([0-9T:Z-]+)\]\s+(p\d{2,3})\s+DONE\s+pass@100=([\d.]+)")


def emit_probe_runs(outdir: str, arms: list[str]) -> None:
    """Per-dose wall-clock and throughput, segmented by the runner's own markers.

    A lane can run several doses back to back, so pairing the Nth bar with the Nth
    'start' line breaks as soon as one dose is still in flight. Segment the log on
    the markers instead and take the last completed bar inside each segment.
    """
    rows = []
    for p in sorted(glob.glob(os.path.join(REPO, "logs", "openr1", "passk-*.log"))):
        stem = os.path.basename(p)[len("passk-"):-len(".log")]
        arm = next((a for a in arms if stem == a or stem.startswith(a + "-")), None)
        if arm is None:
            continue
        lines = open(p, errors="replace").read().replace("\r", "\n").split("\n")
        starts = [(i, m.group(2), m.group(1))
                  for i, ln in enumerate(lines) if (m := _START.search(ln))]
        done = {m.group(2): (m.group(1), float(m.group(3)))
                for ln in lines if (m := _DONE.search(ln))}
        for j, (i, dose, t0) in enumerate(starts):
            end = starts[j + 1][0] if j + 1 < len(starts) else len(lines)
            bar = None
            for ln in lines[i:end]:
                if (m := _BAR.search(ln)):
                    bar = m
            r = {"arm": arm, "lane": stem[len(arm) + 1:] or "-", "dose": dose,
                 "started_utc": t0, "finished_utc": done.get(dose, (None, None))[0],
                 "pass_at_100": done.get(dose, (None, None))[1],
                 "completed": dose in done,
                 "log": os.path.relpath(p, REPO)}
            if bar:
                h, mm, s, sit, tin, tout = bar.groups()
                r.update(gen_seconds=int(h) * 3600 + int(mm) * 60 + int(s),
                         sec_per_sample=float(sit), input_toks_per_s=float(tin),
                         output_toks_per_s=float(tout))
            rows.append(r)
    write_csv(os.path.join(outdir, "probe_runs.csv"), rows,
              ["arm", "lane", "dose", "completed", "pass_at_100", "gen_seconds",
               "sec_per_sample", "input_toks_per_s", "output_toks_per_s",
               "started_utc", "finished_utc", "log"])


# ---------------------------------------------------------------- plots

def make_plots(outdir: str, S: list[dict], ks: list[int]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib unavailable -- CSVs only "
              "(try the base interpreter: /home/alfred/miniconda3/bin/python3)")
        return

    pdir = os.path.join(outdir, "plots")
    os.makedirs(pdir, exist_ok=True)
    arms = sorted({d["_arm"] for d in S})
    cmap = plt.get_cmap("viridis")

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(pdir, name), dpi=140)
        plt.close(fig)
        print(f"  wrote {os.path.relpath(os.path.join(pdir, name), REPO)}")

    def series(arm):
        return sorted([d for d in S if d["_arm"] == arm], key=lambda d: d["_dose_pct"])

    # --- k-resolved metrics: dose on x (one line per k), and k on x (one line per dose)
    for metric in BY_K_METRICS:
        fig, axes = plt.subplots(1, len(arms), figsize=(6.2 * len(arms), 4.4),
                                 squeeze=False, sharey=True)
        for ax, arm in zip(axes[0], arms):
            ser = series(arm)
            for j, k in enumerate(ks):
                xs = [d["_dose_pct"] for d in ser if str(k) in d.get("by_k", {})]
                ys = [_bk(d, k, metric) for d in ser if str(k) in d.get("by_k", {})]
                ax.plot(xs, ys, "o-", color=cmap(j / max(len(ks) - 1, 1)), label=f"k={k}")
            ax.set_title(f"{arm}"); ax.set_xlabel("SFT dose (% of training tokens)")
            ax.grid(alpha=.3)
        axes[0][0].set_ylabel(metric)
        axes[0][-1].legend(fontsize=7, ncol=2)
        _suptitle(fig, f"{metric} vs SFT dose, by group size k", metric)
        save(fig, f"by_k__{metric}__vs_dose.png")

        fig, axes = plt.subplots(1, len(arms), figsize=(6.2 * len(arms), 4.4),
                                 squeeze=False, sharey=True)
        for ax, arm in zip(axes[0], arms):
            ser = series(arm)
            for j, d in enumerate(ser):
                xs = [k for k in ks if str(k) in d.get("by_k", {})]
                ys = [_bk(d, k, metric) for k in xs]
                ax.plot(xs, ys, "o-", color=cmap(j / max(len(ser) - 1, 1)), label=d["_dose"])
            ax.set_xscale("log", base=2); ax.set_xlabel("k (GRPO group size)")
            ax.set_title(arm); ax.grid(alpha=.3)
        axes[0][0].set_ylabel(metric)
        axes[0][-1].legend(fontsize=8)
        _suptitle(fig, f"{metric} vs k, by SFT dose", metric)
        save(fig, f"by_k__{metric}__vs_k.png")

    # --- one panel per scalar metric.
    # Plot only scalars that VARY and are not restatements of another column. The probe
    # summary mixes real metrics with its own configuration (n_prompts, max_tokens, ...)
    # and with redundant aliases (prompt_pass_rate == mean_follow,
    # learnable_band_frac == grad_available_frac, first_gen_ppl == exp(first_gen_nll)).
    # Charting those produces flat lines and duplicate panels that read as corroboration.
    # They stay in passk_scalars.csv -- as constants they are the evidence the probe
    # contract did not drift across doses, which is worth keeping, just not worth plotting.
    nsamp = next((d.get("n_samples_each") for d in S if d.get("n_samples_each")), "n")
    numeric = [m for m in SCALARS if any(isinstance(d.get(m), (int, float)) for d in S)]
    present, dropped = [], []
    for m in numeric:
        vals = [d.get(m) for d in S]
        if len({v for v in vals if v is not None}) <= 1:
            dropped.append(f"{m} (constant)")
            continue
        dup = next((o for o in present if all(
            d.get(m) == d.get(o) for d in S)), None)
        if dup:
            dropped.append(f"{m} (== {dup})")
            continue
        if m == "first_gen_ppl" and "first_gen_nll" in present:
            dropped.append("first_gen_ppl (== exp(first_gen_nll))")
            continue
        present.append(m)
    if dropped:
        print("  [plots] skipping uninformative scalars: " + ", ".join(dropped))
    ncol = 4
    nrow = math.ceil(len(present) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.0 * nrow), squeeze=False)
    for i, m in enumerate(present):
        ax = axes[i // ncol][i % ncol]
        for arm in arms:
            ser = [d for d in series(arm) if isinstance(d.get(m), (int, float))]
            ax.plot([d["_dose_pct"] for d in ser], [d[m] for d in ser], "o-", label=arm)
        ax.set_title(_scalar_label(m, nsamp), fontsize=9)
        ax.set_xlabel("dose %"); ax.grid(alpha=.3)
        ax.tick_params(labelsize=8)
        if i == 0:
            ax.legend(fontsize=8)
    for i in range(len(present), nrow * ncol):
        axes[i // ncol][i % ncol].axis("off")
    fig.suptitle("Scalar probe metrics vs SFT dose")
    save(fig, "scalars__vs_dose.png")

    # Each scalar also standalone, so a single metric can be dropped into a doc.
    for m in present:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for arm in arms:
            ser = [d for d in series(arm) if isinstance(d.get(m), (int, float))]
            ax.plot([d["_dose_pct"] for d in ser], [d[m] for d in ser], "o-", label=arm)
        ax.set_xlabel("SFT dose (% of training tokens)")
        ax.set_ylabel(_scalar_label(m, nsamp))
        ax.set_title(_scalar_label(m, nsamp)); ax.grid(alpha=.3); ax.legend(fontsize=8)
        save(fig, f"scalar__{m}.png")

    # --- per-prompt solve-count distribution: where coverage is actually gained/lost
    fig, axes = plt.subplots(1, len(arms), figsize=(6.4 * len(arms), 4.2), squeeze=False)
    edges = [0, 1, 2, 6, 21, 51, 81, 100, 101]
    labels = ["0", "1", "2-5", "6-20", "21-50", "51-80", "81-99", "100"]
    for ax, arm in zip(axes[0], arms):
        ser = series(arm)
        w = 0.8 / max(len(ser), 1)
        for j, d in enumerate(ser):
            cc = d.get("correct_counts") or []
            counts = [sum(1 for c in cc if edges[b] <= c < edges[b + 1])
                      for b in range(len(labels))]
            ax.bar([x + j * w for x in range(len(labels))], counts, width=w,
                   color=cmap(j / max(len(ser) - 1, 1)), label=d["_dose"])
        ax.set_xticks([x + 0.4 for x in range(len(labels))]); ax.set_xticklabels(labels)
        ax.set_xlabel("# correct out of 100 samples"); ax.set_ylabel("# prompts")
        ax.set_title(arm); ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
    fig.suptitle("Per-prompt solve-count distribution (coverage structure)")
    save(fig, "solve_count_distribution.png")

    # --- pass@1 decomposed into the stopped vs capped contribution
    rows = _completion_split(S)
    if rows:
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        for arm in arms:
            ser = [r for r in rows if r["arm"] == arm]
            if not ser:
                continue
            ser.sort(key=lambda r: r["dose_pct"])
            xs = [r["dose_pct"] for r in ser]
            ax.plot(xs, [r["contrib_stop"] for r in ser], "o-", label=f"{arm}: stopped")
            ax.plot(xs, [r["contrib_cap"] for r in ser], "s--", label=f"{arm}: capped")
            ax.plot(xs, [r["contrib_stop"] + r["contrib_cap"] for r in ser], "^:",
                    label=f"{arm}: total (=pass@1)")
        ax.set_xlabel("SFT dose (% of training tokens)")
        ax.set_ylabel("contribution to pass@1")
        ax.set_title("pass@1 = P(stop)*score|stop + P(cap)*score|cap")
        ax.grid(alpha=.3); ax.legend(fontsize=8)
        save(fig, "pass1_decomposition.png")

    # --- SFT train/val curves on the same token axis as the dose marks, so the
    #     probe metrics can be read against where validation loss stopped moving.
    for arm in arms:
        st = os.path.join(ROOT, "runs-openr1", arm, "trainer_state.json")
        if not os.path.exists(st):
            continue
        hist = json.load(open(st)).get("log_history", [])
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        for key, style in (("loss", "-"), ("val_math_loss", "o-"), ("val_overall_loss", "s-")):
            pts = [(e["tokens_seen"], e[key]) for e in hist
                   if e.get(key) is not None and e.get("tokens_seen") is not None]
            if pts:
                ax.plot([x for x, _ in pts], [y for _, y in pts], style,
                        ms=3, lw=1.2, label=key)
        for d in series(arm):
            if d["_tokens_seen"]:
                ax.axvline(d["_tokens_seen"], color="grey", ls=":", lw=.8)
                ax.annotate(d["_dose"], (d["_tokens_seen"], ax.get_ylim()[1]),
                            fontsize=7, ha="center", va="top", color="grey")
        ax.set_xlabel("training tokens seen"); ax.set_ylabel("loss")
        ax.set_title(f"SFT curve, arm={arm} (dotted = probe dose marks)")
        ax.grid(alpha=.3); ax.legend(fontsize=8)
        save(fig, f"sft_curve__{arm}.png")


# The scalar grad_available_frac / mean_reward_std in the summary JSON are the k=n
# values (a group of all 100 samples) -- NOT the group size GRPO trains at. Say so on
# the axis, because the by_k plots give a materially different number at k=8/16.
_AT_KN = {"grad_available_frac", "mean_reward_std", "learnable_band_frac"}


def _scalar_label(m, n):
    return f"{m} @k={n}" if m in _AT_KN else m


def _suptitle(fig, title, metric):
    """Title plus the metric's closed form, so a plot is readable standalone."""
    note = METRIC_NOTE.get(metric)
    fig.suptitle(title + (f"\n{note}" if note else ""),
                 fontsize=11 if not note else 10)


def _bk(d, k, metric):
    bk = d["by_k"][str(k)]
    if metric == "pass_at_k":
        return d.get("pass_at_k", {}).get(str(k), bk.get("pass_at_k"))
    return bk.get(metric)


def _completion_split(S):
    """P(finish)*score|finish per dose -- the additive decomposition of pass@1."""
    out = []
    for d in S:
        f = d.get("completions_file") or (d["_path"] + ".completions.jsonl.gz")
        if not os.path.exists(f):
            continue
        n = {"stop": 0, "cap": 0}
        sc = {"stop": 0.0, "cap": 0.0}
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if "_meta" in r:
                    continue
                key = "stop" if r.get("finish_reason") == "stop" else "cap"
                n[key] += 1
                sc[key] += r.get("score") or 0.0
        tot = n["stop"] + n["cap"]
        if not tot:
            continue
        out.append({"arm": d["_arm"], "dose": d["_dose"], "dose_pct": d["_dose_pct"],
                    "contrib_stop": sc["stop"] / tot, "contrib_cap": sc["cap"] / tot})
    return out


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=["bs128head"])
    ap.add_argument("--passk_dir", default=os.path.join(ROOT, "eval/openr1/passk"))
    ap.add_argument("--out", default=os.path.join(REPO, "results"))
    ap.add_argument("--no_completions", action="store_true",
                    help="skip the .jsonl.gz scan (fast, but drops the stop/cap split)")
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args()

    print(f"reading {args.passk_dir}")
    S = load_summaries(args.passk_dir, args.arms)
    if not S:
        print("no finished probe summaries found -- nothing to do", file=sys.stderr)
        return 1
    print(f"loaded {len(S)} (arm, dose) results\n")

    os.makedirs(args.out, exist_ok=True)
    emit_scalars(args.out, S)
    ks = emit_by_k(args.out, S)
    emit_per_prompt(args.out, S)
    if not args.no_completions:
        emit_completions(args.out, S)
    emit_sft_curve(args.out, args.arms)
    emit_probe_runs(args.out, args.arms)
    if not args.no_plots:
        make_plots(args.out, S, ks)

    print(f"\ndone -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
