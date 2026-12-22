"""Report for the mixed SFT->GRPO allocation experiment (configs/exp/$EXP/mix.yaml).

    EXP=qwen3-1.7b-sft2rl <python with matplotlib> src/plot_mix.py

Compares, at one $ budget on the same base model: pure RL (SFT fraction 0), the mixed variants, and
pure SFT on the same trace scenario (fraction 1), all from the pure study named by mix.yaml base_exp (runs/<base_exp>, eval_results/<base_exp>).
Writes reports/$EXP/results.md, all_metrics_vs_cost.png, all_metrics_vs_steps.png, all_metrics_vs_flops.png and
all_metrics_final_vs_sft_fraction.png, and val_temp0.6_vs_temp1.0.png when the temp-1.0 re-evaluations exist
(one panel per metric in plot.COLS).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

from plot import COLS, INK, INK2, BASE_GRAY, SERIES, fmt, md_table, metric, pct, style

ROOT = Path(__file__).resolve().parents[1]
EXP = os.environ.get("EXP", "qwen3-1.7b-sft2rl").strip()
MIX = yaml.safe_load((ROOT / "configs/exp" / EXP / "mix.yaml").read_text())
RUNS, EVAL, REP = ROOT / "runs" / EXP, ROOT / "eval_results" / EXP, ROOT / "reports" / EXP
BASE_EXP = MIX.get("base_exp", "qwen3-1.7b")          # pure-allocation study on the same base model
MODEL = MIX.get("model_name", "Qwen3-1.7B-Base")
PURE_RUNS, PURE_EVAL = ROOT / "runs" / BASE_EXP, ROOT / "eval_results" / BASE_EXP
BATCH = yaml.safe_load((ROOT / "configs/rl.yaml").read_text())["train_batch_prompts"]


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def ev(tag, root=EVAL):
    return jl(root / tag / "summary.json")


def cells(tag, root=EVAL):
    e = ev(tag, root)
    return [fmt(metric(e, s, m)) for s, m, _ in COLS] + [pct(metric(e, "val", "truncated_frac"))]


def pool_size():
    idx = jl(ROOT / "data/splits/indices.json")
    return len(idx["pool_orig_idx_in_purchase_order"])


def variants():
    """One dict per allocation, ordered by SFT fraction: pure RL, mixes, pure SFT."""
    P = pool_size()
    out = []
    rl = jl(PURE_RUNS / "rl/main/summary.json")
    rl_pts = jl(PURE_RUNS / "rl/main/eval_index.json") or []
    if rl:
        out.append({"name": "pure RL", "frac": 0.0, "root": PURE_EVAL, "sft": None, "rl": rl, "rl_pts": rl_pts,
                    "rl_dir": PURE_RUNS / "rl/main", "n": 0, "rl_pool": P, "final_tag": rl_pts[-1]["tag"] if rl_pts else None})
    for name, frac in MIX["variants"].items():
        sft, rl = jl(RUNS / "sft" / name / "summary.json"), jl(RUNS / "rl" / name / "summary.json")
        sft_pts = jl(RUNS / "sft" / name / "eval_index.json") or []
        rl_pts = jl(RUNS / "rl" / name / "eval_index.json") or []
        best = next((p for p in sft_pts if p["kind"] == "best"), None)
        out.append({"name": name, "frac": frac, "root": EVAL, "sft": sft, "rl": rl, "sft_best": best, "sft_idx": sft_pts, "rl_pts": rl_pts,
                    "rl_dir": RUNS / "rl" / name, "sft_dir": RUNS / "sft" / name, "n": sft["n_traces"] if sft else None, "rl_pool": P - sft["n_traces"] if sft else None,
                    "final_tag": rl_pts[-1]["tag"] if rl_pts else None})
    sc = MIX["scenario"]
    sft = jl(PURE_RUNS / "sft" / sc / "summary.json")
    pts = jl(PURE_RUNS / "sft" / sc / "eval_index.json") or []
    best = next((p for p in pts if p["kind"] == "best"), None)
    if sft:
        out.append({"name": f"pure SFT ({sc.split('@')[0]})", "frac": 1.0, "root": PURE_EVAL, "sft": sft, "rl": None,
                    "sft_best": best, "sft_idx": pts, "rl_pts": [], "sft_dir": PURE_RUNS / "sft" / sc, "n": sft["n_traces"], "rl_pool": 0,
                    "final_tag": best["tag"] if best else None})
    for i, v in enumerate(out):
        v.update(color=SERIES[i % len(SERIES)], marker="o", label=f"{v['name']} (SFT share {v['frac']:.2f})")
    # counterfactual switch points (mix.yaml switch_runs): GRPO from another checkpoint of a variant's SFT run;
    # drawn in darker shades of that variant's color with their own marker (GRPO segment only)
    for k, (name, sw) in enumerate((MIX.get("switch_runs") or {}).items()):
        par = next(v for v in out if v["name"] == sw["sft"])
        rl, rl_pts = jl(RUNS / "rl" / name / "summary.json"), jl(RUNS / "rl" / name / "eval_index.json") or []
        start = next((p for p in par["sft_idx"] if p["label"] == sw["start"]), None)
        if not (rl and start):
            continue
        ep = start.get("epoch") or float(sw["start"].split("_")[1])
        start = dict(start, epoch=ep)
        out.append({**par, "name": name, "rl": rl, "rl_pts": rl_pts, "rl_dir": RUNS / "rl" / name, "sft_best": start,
                    "switch": True, "sft_stop_step": start["step"], "final_tag": rl_pts[-1]["tag"] if rl_pts else None,
                    "color": SWITCH_SHADES[k % len(SWITCH_SHADES)], "marker": SWITCH_MARKERS[k % len(SWITCH_MARKERS)],
                    "label": f"{par['name']}, GRPO from SFT epoch {ep:g} (switch run)"})
    return out


# switch runs: darker amber shades of sft75_rl25 (SERIES[3]) + distinct markers (identity never by color alone)
SWITCH_SHADES = ["#b07800", "#6e4b00"]
SWITCH_MARKERS = ["^", "v"]


def table(vs):
    md = [f"# {MODEL}: mixed SFT -> GRPO allocation at $500", "",
          f"_Generated by `src/plot_mix.py` (EXP={EXP}). SFT = {MIX['scenario'].split('@')[0]} traces "
          "(min-val-loss checkpoint), then GRPO from it on the remaining, disjoint problems. Pure RL and pure SFT "
          "rows come from the original study (same base model, same settings). Spend = traces + training GPU; "
          "evaluation is not charged. Bold = best in column._", ""]
    rows = [["Base", "–", "0"] + cells("base", PURE_EVAL)]
    for v in vs:
        if v["final_tag"] and ev(v["final_tag"], v["root"]):
            usd = (v["rl"] or v["sft"])["cum_total_usd"]
            rows.append([v["name"], f"{v['frac']:.2f}", f"{usd:.0f}"] + cells(v["final_tag"], v["root"]))
        else:
            rows.append([v["name"] + " (not finished)", f"{v['frac']:.2f}", "–"] + ["–"] * (len(COLS) + 1))
    md += ["## Final scores by allocation", ""]
    md += md_table(["Allocation", "SFT share (planned)", "Total $"] + [h for _, _, h in COLS] + ["Val cut off"], rows,
                   bold_cols=range(3, 3 + len(COLS)))
    md += ["", "Final = last GRPO checkpoint (pure RL and mixes) or SFT min-val-loss checkpoint (pure SFT)."
           + (" `*_from_ep*` = switch runs: GRPO from a different checkpoint of the same SFT run (see its section)."
              if MIX.get("switch_runs") else ""), ""]

    rows = []
    for v in vs:
        s, r = v["sft"], v["rl"]
        if v.get("switch"):   # SFT ledger up to the start checkpoint = the GRPO run's prior spend
            s = dict(s, cum_total_usd=r["prior_usd"], cum_gpu_usd=r["prior_usd"] - s["cum_trace_usd"],
                     epochs_trained=v["sft_best"]["epoch"], stop_reason=f"switch at epoch {v['sft_best']['epoch']:g}")
        sft_usd = s["cum_total_usd"] if s else 0.0
        rl_usd = (r["cum_total_usd"] - r.get("prior_usd", 0.0)) if r else 0.0
        rows.append([v["name"], f"{v['n']:,}" if v["n"] is not None else "–",
                     f"{s['cum_trace_usd']:.2f}" if s else "0.00", f"{s['cum_gpu_usd']:.2f}" if s else "0.00",
                     f"{s['epochs_trained']:.2f}" if s else "–", f"`{s['stop_reason']}`" if s else "–",
                     f"{v['rl_pool']:,}" if v["rl_pool"] is not None else "–",
                     f"{rl_usd:.2f}" if r else ("–" if v["frac"] < 1 else "0.00"), str(r["steps"]) if r else "–",
                     f"{r['steps'] * BATCH / v['rl_pool']:.2f}" if r and v["rl_pool"] else "–",
                     f"{sft_usd / 500:.2f} / {rl_usd / 500:.2f}" if (s or r) else "–",
                     f"{(r or s)['cum_total_usd']:.2f}" if (r or s) else "–"])
    md += ["## Spend", ""]
    md += md_table(["Allocation", "SFT traces", "Trace $", "SFT GPU $", "SFT epochs", "SFT stop", "GRPO pool",
                    "GRPO $", "GRPO steps", "GRPO epochs", "Actual SFT / GRPO share", "Total $"], rows, n_left=1)
    md += ["", "SFT problems are the first n of the fixed purchase order; GRPO prompts are the rest of the pool "
           f"({BATCH} prompts per step). SFT money left by early stopping goes to GRPO.", ""]

    for v in vs:
        if not v["sft"] or v["frac"] in (0, 1.0):   # mixed runs, from the moment SFT finishes
            continue
        rows = []
        path, after = sft_chain(v)
        for p in path[:-1]:
            if ev(p["tag"]):
                rows.append([f"SFT epoch {p['epoch']:g} (step {p['step']})", f"{p['cum_usd']:.0f}"] + cells(p["tag"]))
        b = v.get("sft_best")
        if b and ev(b["tag"]):
            what = "SFT" if v.get("switch") else "SFT best"
            rows.append([f"{what} (ep {b.get('epoch', 0):g}, step {b.get('step')}) = GRPO start", f"{b['cum_usd']:.0f}"] + cells(b["tag"]))
        for p in after:
            if ev(p["tag"]):
                lab = f"epoch {p['epoch']:g}" if p.get("epoch") is not None else p["label"]
                rows.append([f"SFT {lab} (step {p['step']}, after {'start' if v.get('switch') else 'best'}; not used)",
                             f"{p['cum_usd']:.0f}"] + cells(p["tag"]))
        for p in v["rl_pts"]:
            if ev(p["tag"]):
                rows.append([f"GRPO step {p.get('step')}", f"{p['cum_usd']:.0f}"] + cells(p["tag"]))
        md += [f"## {v['name']}: by checkpoint", ""]
        if v.get("switch"):
            md += [f"Counterfactual switch point: same SFT run as {MIX['switch_runs'][v['name']]['sft']}, GRPO from its "
                   f"epoch-{v['sft_best']['epoch']:g} checkpoint instead of the min-val-loss one; the ledger starts at the spend "
                   "when that checkpoint existed (same GRPO pool, settings and seed).", ""]
        md += md_table(["Checkpoint", "Spend ($)"] + [h for _, _, h in COLS] + ["Val cut off"], rows,
                       bold_cols=range(2, 2 + len(COLS)), n_left=1)
        md += [""]
    names = ", ".join(h for _, _, h in COLS)
    md += ["## Plots", "", f"`all_metrics_vs_*`: one panel per benchmark metric, mean@k next to pass@k "
           f"({', '.join(h for _, _, h in PANELS)}); `*_final_vs_sft_fraction*`: one panel per metric ({names}):", "",
           "- `all_metrics_vs_cost.png`: each metric against cumulative spend for every allocation (base, evaluated SFT checkpoints, each GRPO "
           "checkpoint; dashed = SFT up to its best checkpoint, dotted hollow = SFT checkpoints after the best, solid = GRPO, diamond = GRPO start), "
           "plus val mean response length, val share finished before the 8,192-token cap, and GRPO training reward and entropy "
           "(training rollouts at temp 1.0 on each run's own GRPO prompts, 10-step rolling mean; evaluations do not measure entropy)",
           "- `all_metrics_vs_steps.png`: the same panels against training steps (SFT then GRPO steps counted alike; "
           "same line styles; dotted vertical line = GRPO start)",
           "- `all_metrics_vs_flops.png`: the same panels against estimated cumulative student training FLOPs (log scale; "
           "SFT 6N and GRPO 10N per token plus attention, teacher trace generation not counted; formula in `src/plot_mix.py`)",
           "- `all_metrics_final_vs_sft_fraction.png`: each metric of the final checkpoint against the SFT share of the budget",
           *(["- Switch runs (`mix.yaml` `switch_runs`): darker shades of their SFT run's color with their own marker; on the "
              "spend / steps / FLOPs plots only their GRPO segment is drawn, from their start checkpoint (diamond); on the "
              "final-vs-share plots they are separate points just right of their share"] if MIX.get("switch_runs") else []),
           "- `val_temp0.6_vs_temp1.0.png` (when `eval_results/<EXP>/temp1.0` exists): val mean@8, pass@8, response length and "
           "finished share at the evaluation sampling (temp 0.6, top_p 0.95) and at the GRPO rollout sampling (temp 1.0, "
           "top_p 1.0), on the checkpoints re-evaluated at both, plus the final checkpoint against SFT share at each",
           "- `all_metrics_final_vs_sft_fraction_temp1.0.png`: `all_metrics_final_vs_sft_fraction.png` with the final checkpoints "
           "evaluated at temp 1.0, top_p 1.0 (val from `temp1.0/`, benchmarks from `temp1.0_bench/`); gray dashed = temp 0.6", ""]
    (REP / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def slug(s, m):
    return f"{s}_{m.replace('@', '')}" if s == "val" else s


def ylabel(s, m, h):
    return h if (s == "val" or m in h) else f"{h} ({m})"


def emetric(e, s, m):
    """metric() plus derived ones: terminated = share of samples that ended before the token cap."""
    if m == "terminated":
        t = metric(e, s, "truncated_frac")
        return None if t is None else 1 - t
    return metric(e, s, m)


# panels of all_metrics_vs_cost.png beyond COLS (evaluation sampling: temp 0.6, 8192 tokens)
# panels of the all_metrics_vs_* plots: each benchmark's mean@k next to its pass@k, then EXTRA
PANELS = [("val", "mean@8", "Val mean@8"), ("val", "pass@8", "Val pass@8"),
          ("math500", "mean@4", "MATH-500 mean@4"), ("math500", "pass@4", "MATH-500 pass@4"),
          ("aime24", "mean@16", "AIME24 mean@16"), ("aime24", "pass@16", "AIME24 pass@16"),
          ("aime25", "mean@16", "AIME25 mean@16"), ("aime25", "pass@16", "AIME25 pass@16"),
          ("amc23", "mean@16", "AMC23 mean@16"), ("amc23", "pass@16", "AMC23 pass@16")]


def grid(plt):
    """4x4 figure for the all_metrics_vs_* plots: rows 1-3 = PANELS + EXTRA (12 evaluation panels),
    row 4 = the two GRPO training curves (two empty cells switched off)."""
    fig, axes = plt.subplots(4, 4, figsize=(21, 17), dpi=150)
    axes[3, 2].axis("off")
    axes[3, 3].axis("off")
    return fig, list(axes.flat[:12]), list(axes[3, :2])


EXTRA = [("val", "mean_response_tokens", "Val mean response length (tokens)"),
         ("val", "terminated", "Val finished before 8,192-token cap")]


def train_curve(run_dir, key, window=10, by="cost"):
    """A verl training metric per GRPO step (e.g. actor/entropy, critic/score/mean; training rollouts at
    temp 1.0) against cumulative spend (by="cost") or GRPO step (by="steps"), as a rolling mean over `window` steps."""
    if not run_dir or not run_dir.exists():
        return [], []
    ent = {}
    for f in sorted(run_dir.glob("verl_metrics_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if key in r.get("data", {}):
                ent[r["step"]] = r["data"][key]
    usd = {}
    for line in (run_dir / "cost.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("step") and "unit_usd" in r:
            usd[r["step"]] = r["cum_total_usd"]
    steps = sorted(k for k in ent if k in usd)
    ys = [ent[k] for k in steps]
    sm = [sum(ys[max(0, i - window + 1):i + 1]) / len(ys[max(0, i - window + 1):i + 1]) for i in range(len(ys))]
    return (steps if by == "steps" else [usd[k] for k in steps]), sm


def sft_chain(v):
    """A run's evaluated SFT checkpoints in step order: `path` = intermediate epoch checkpoints before the
    min-val-loss checkpoint, then that checkpoint (GRPO starts from it); `after` = checkpoints after it
    (training continued until val loss rose; not used by GRPO)."""
    b = v.get("sft_best")
    if not b or not v["sft"]:
        return [], []
    pts = {p["step"]: p for p in v.get("sft_idx", []) if p.get("step") and p["kind"] in ("epoch", "final")}
    return [pts[k] for k in sorted(pts) if k < b["step"]] + [b], [pts[k] for k in sorted(pts) if k > b["step"]]


def draw_eval(ax, v, c, s, m, xs, xr, base_x, root=None):
    """One allocation on one evaluation panel. xs / xr map an SFT / GRPO eval point to x (None = skip);
    base_x is the base model's x (None on a log axis). Dashed = SFT path (base -> epoch checkpoints -> best),
    dotted with hollow markers = SFT checkpoints after the best, solid = GRPO from the best, diamond = switch.
    root overrides where the evaluations are read from (e.g. TEMP1); the base point is then skipped.
    Returns the x of the GRPO start (SFT best), or None."""
    y = lambda p: emetric(ev(p["tag"], root or v["root"]), s, m)
    xy = lambda pts, f: [(f(p), y(p)) for p in pts if f(p) is not None and y(p) is not None]
    base_v = None if root else emetric(ev("base", PURE_EVAL), s, m)
    base = [(base_x, base_v)] if base_x is not None and base_v is not None else []
    path, after = sft_chain(v)
    sp, ap, rp = xy(path, xs), xy(after, xs), xy(v["rl_pts"], xr)
    kw = dict(color=c, linewidth=2, marker=v.get("marker", "o"), markersize=6 if v.get("switch") else 5,
              markeredgecolor="white", markeredgewidth=1.5)
    if v.get("switch"):             # counterfactual switch run: its SFT path is the parent variant's line
        sp, ap = sp[-1:], []
    elif sp:
        ax.plot(*zip(*(base + sp)), linestyle="--", **kw)
        if ap:
            ax.plot(*zip(*([sp[-1]] + ap)), color=c, linewidth=1.2, linestyle=":", zorder=1.9)
            ax.plot(*zip(*ap), linestyle="none", marker="o", markersize=5, markerfacecolor="white",
                    markeredgecolor=c, markeredgewidth=1.2)
    if rp:
        ax.plot(*zip(*((sp[-1:] if sp else base) + rp)), **kw)
    if sp and rp:
        ax.plot([sp[-1][0]], [sp[-1][1]], marker="D", markersize=8, color=c, markeredgecolor="white",
                markeredgewidth=1.5, linestyle="none", zorder=5)
        return sp[-1][0]
    return None


def style_handles(Line2D):
    return {"SFT segment (epoch checkpoints -> best)": Line2D([], [], color=INK2, linewidth=2, linestyle="--"),
            "SFT after best (not used by GRPO)": Line2D([], [], color=INK2, linewidth=1.2, linestyle=":", marker="o",
                                                         markersize=5, markerfacecolor="white", markeredgecolor=INK2),
            "GRPO segment": Line2D([], [], color=INK2, linewidth=2),
            "SFT best = GRPO start": Line2D([], [], color=INK2, marker="D", markersize=7, markeredgecolor="white",
                                            linestyle="none")}


def plots(vs):
    """Two 2x3 grids, one panel per metric in COLS: score vs. spend, and final score vs. SFT share."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eval_axes, train_axes = grid(plt)
    from matplotlib.lines import Line2D
    handles = {}
    usd = lambda p: p.get("cum_usd")
    for ax, (s, m, h) in zip(eval_axes, PANELS + EXTRA):
        base_v = emetric(ev("base", PURE_EVAL), s, m)
        for i, v in enumerate(vs):
            c = v["color"]
            draw_eval(ax, v, c, s, m, usd, usd, 0.0)
            handles.setdefault(v["label"],
                               Line2D([], [], color=c, linewidth=2, marker=v["marker"], markersize=6, markeredgecolor="white"))
        if base_v is not None:
            handles["base model"], = ax.plot([0], [base_v], marker="o", markersize=6, color=BASE_GRAY, linestyle="none")
        style(ax, "cumulative spend ($, traces + training GPU)", ylabel(s, m, h))
        ax.set_title(h, color=INK, fontsize=11, loc="left")
    train = [("critic/score/mean", "reward (share correct, 10-step mean)",
              "GRPO training reward (own prompt pool, temp 1.0)"),
             ("actor/entropy", "entropy (nats/token, 10-step mean)", "GRPO training entropy (rollouts, temp 1.0)")]
    for ax, (key, yl, title) in zip(train_axes, train):
        for i, v in enumerate(vs):
            xs, ys = train_curve(v.get("rl_dir"), key)
            if xs:
                ln, = ax.plot(xs, ys, color=v["color"], linewidth=2)
                handles.setdefault(v["label"], ln)
        style(ax, "cumulative spend ($, traces + training GPU)", yl)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    handles.update(style_handles(Line2D))
    fig.suptitle(f"Score vs. spend, by SFT/GRPO allocation ({MODEL}, $500)", color=INK, fontsize=13, x=0.01, ha="left")
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=4, frameon=False,
               fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.98))
    fig.savefig(REP / "all_metrics_vs_cost.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=150)
    for ax, (s, m, h) in zip(axes.flat, COLS):
        base_v = metric(ev("base", PURE_EVAL), s, m)
        pts = [(v["frac"], metric(ev(v["final_tag"], v["root"]), s, m)) for v in vs if v["final_tag"] and not v.get("switch")]
        pts = [(x, y) for x, y in pts if y is not None]
        ax.plot([x for x, _ in pts], [y for _, y in pts], color=SERIES[0], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label="final checkpoint")
        for x, y in pts:
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=INK2)
        switch_points(ax, vs, lambda v: metric(ev(v["final_tag"], v["root"]), s, m))
        if base_v is not None:
            ax.axhline(base_v, color=BASE_GRAY, linewidth=1, linestyle=":", label="base model")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0\n(pure RL)", "0.25", "0.5", "0.75", "1\n(pure SFT)"])
        style(ax, "share of the $500 budget given to SFT", ylabel(s, m, h))
        ax.margins(y=0.15)                                 # room for the value labels under the title
        ax.set_title(h, color=INK, fontsize=11, loc="left")
    hs, ls = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(f"Final score vs. SFT share of the budget ({MODEL}, $500)", color=INK, fontsize=13, x=0.01, ha="left")
    fig.legend(hs, ls, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(REP / "all_metrics_final_vs_sft_fraction.png")
    plt.close(fig)
    # superseded per-metric files from earlier versions of this script
    for f in list(REP.glob("*_vs_cost.png")) + list(REP.glob("*_vs_sft_fraction.png")):
        if f.name not in ("all_metrics_vs_cost.png", "all_metrics_final_vs_sft_fraction.png", "all_metrics_vs_steps.png",
                          "all_metrics_vs_flops.png", "val_temp0.6_vs_temp1.0.png",
                          "all_metrics_final_vs_sft_fraction_temp1.0.png"):
            f.unlink()


def switch_points(ax, vs, val):
    """Switch runs on a final-vs-share panel: own marker and shade, offset right of their share, value label."""
    for k, v in enumerate(w for w in vs if w.get("switch") and w["final_tag"]):
        y = val(v)
        if y is None:
            continue
        x = v["frac"] + 0.045 * (k + 1)
        ax.plot([x], [y], marker=v["marker"], markersize=8, color=v["color"], markeredgecolor="white", linestyle="none",
                label=f"final, {v['label']}")
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(9, -3), ha="left", fontsize=7, color=INK2)


def plots_steps(vs):
    """all_metrics_vs_steps.png: the panels of all_metrics_vs_cost.png against optimizer steps. SFT steps
    (128 sequences each) and GRPO steps (128 prompts x 8 rollouts each) are counted alike. GRPO starts from
    the SFT min-val-loss checkpoint, so a mixed run's GRPO step k is plotted at x = SFT best step + k; SFT
    checkpoints after the best (up to the val-loss upturn) are a dotted side branch (draw_eval). The diamond
    and dotted vertical line mark the switch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    def off(v):
        b = v.get("sft_best")
        return (b.get("step") or 0) if (b and v["sft"]) else 0

    fig, eval_axes, train_axes = grid(plt)
    handles = {}
    for ax, (s, m, h) in zip(eval_axes, PANELS + EXTRA):
        base_v = emetric(ev("base", PURE_EVAL), s, m)
        for i, v in enumerate(vs):
            c = v["color"]
            o = off(v)
            sw = draw_eval(ax, v, c, s, m, lambda p: p.get("step"),
                           lambda p, o=o: o + p["step"] if p.get("step") else None, 0)
            if sw is not None:                       # SFT -> GRPO switch
                ax.axvline(sw, color=c, linewidth=1, linestyle=":", alpha=0.8)
            handles.setdefault(v["label"],
                               Line2D([], [], color=c, linewidth=2, marker=v["marker"], markersize=6, markeredgecolor="white"))
        if base_v is not None:
            handles["base model"], = ax.plot([0], [base_v], marker="o", markersize=6, color=BASE_GRAY, linestyle="none")
        style(ax, "training steps (SFT then GRPO)", ylabel(s, m, h))
        ax.set_title(h, color=INK, fontsize=11, loc="left")
    train = [("critic/score/mean", "reward (share correct, 10-step mean)",
              "GRPO training reward (own prompt pool, temp 1.0)"),
             ("actor/entropy", "entropy (nats/token, 10-step mean)", "GRPO training entropy (rollouts, temp 1.0)")]
    for ax, (key, yl, title) in zip(train_axes, train):
        for i, v in enumerate(vs):
            xs, ys = train_curve(v.get("rl_dir"), key, by="steps")
            if xs:
                o = off(v)
                ax.plot([o + x for x in xs], ys, color=v["color"], linewidth=2)
                if o:
                    ax.axvline(o, color=v["color"], linewidth=1, linestyle=":", alpha=0.8)
        style(ax, "training steps (SFT then GRPO)", yl)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    handles.update(style_handles(Line2D))
    handles["GRPO start (dotted vertical line)"] = Line2D([], [], color=INK2, linewidth=1, linestyle=":")
    fig.suptitle(f"Score vs. training steps, by SFT/GRPO allocation ({MODEL}, $500)", color=INK, fontsize=13,
                 x=0.01, ha="left")
    fig.text(0.01, 0.962, "SFT step = 128 sequences; GRPO step = 128 prompts x 8 rollouts. A mixed run's GRPO starts "
             "from its SFT best checkpoint; SFT checkpoints after it (until the val-loss upturn stop) are a dotted side branch.",
             color=INK2, fontsize=9, ha="left")
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=4, frameon=False,
               fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.955))
    fig.savefig(REP / "all_metrics_vs_steps.png")
    plt.close(fig)


# ---------------------------------------------------------------- student training FLOPs (estimate)
# Model FLOPs of the student only (teacher trace generation is not counted; activation recomputation from
# gradient checkpointing is not counted, as in MFU accounting). Per token: N = matmul parameters (all
# linear layers + lm_head; embedding lookup is free), forward = 2N plus causal attention 2*L*d_attn*S
# (QK^T and AV over an average context of S/2, S = sequence length, approximated by the step's mean length).
#   SFT step:  3 x forward (forward + backward) over every packed token
#   GRPO step: rollout forward (vLLM) + old log-prob forward + update (3 x forward) = 5 x forward
GRPO_FWD_MULT, SFT_FWD_MULT = 5, 3


def arch():
    dc = yaml.safe_load((ROOT / "configs/data.yaml").read_text())
    over = ROOT / "configs/exp" / EXP / "data.yaml"
    if over.exists():
        dc.update(yaml.safe_load(over.read_text()) or {})
    c = json.loads((ROOT / dc["model_path"] / "config.json").read_text())
    d, L, hd = c["hidden_size"], c["num_hidden_layers"], c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    q, kv = c["num_attention_heads"] * hd, c["num_key_value_heads"] * hd
    per_layer = d * q + 2 * d * kv + q * d + 3 * d * c["intermediate_size"]
    return {"N": L * per_layer + d * c["vocab_size"], "L": L, "d_attn": q}


def fwd_flops(tokens, mean_len, a):
    return tokens * (2 * a["N"] + 2 * a["L"] * a["d_attn"] * mean_len)


def sft_flops(sft_dir, a):
    """{step: cumulative student FLOPs} of an SFT run, from the per-step packed token counts in cost.jsonl."""
    out, cum = {}, 0.0
    f = sft_dir / "cost.jsonl" if sft_dir else None
    if not f or not f.exists():
        return out
    B = yaml.safe_load((ROOT / "configs/sft.yaml").read_text())["global_batch_seqs"]
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r.get("step") and "tokens" in r:
            cum += SFT_FWD_MULT * fwd_flops(r["tokens"], r["tokens"] / B, a)
            out[r["step"]] = cum
    return out


def grpo_flops(rl_dir, a):
    """{step: cumulative student FLOPs} of a GRPO run, from verl's per-step token counts."""
    out, per = {}, {}
    if not rl_dir or not rl_dir.exists():
        return out
    for f in sorted(rl_dir.glob("verl_metrics_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            d = r.get("data", {})
            if "perf/total_num_tokens" in d:
                S = d["prompt_length/mean"] + d["response_length/mean"]
                per[r["step"]] = GRPO_FWD_MULT * fwd_flops(d["perf/total_num_tokens"], S, a)
    cum = 0.0
    for k in sorted(per):
        cum += per[k]
        out[k] = cum
    return out


def plots_flops(vs):
    """all_metrics_vs_flops.png: the panels of all_metrics_vs_cost.png against cumulative student training
    FLOPs (log scale). SFT checkpoints sit at the SFT FLOPs up to their step; a mixed run's GRPO checkpoints
    at all SFT FLOPs spent (including the steps after the best checkpoint, up to the val-loss stop, as on the
    $ axis) + GRPO FLOPs. Line styles as in draw_eval; the dotted vertical line is where GRPO starts.
    Base model = gray dotted line (FLOPs 0 is off the log axis)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    a = arch()
    fl = {}
    for v in vs:
        sf = sft_flops(v.get("sft_dir"), a) if v["sft"] else {}
        gf = grpo_flops(v.get("rl_dir"), a)
        # all SFT FLOPs spent before GRPO: the whole SFT run, or (switch runs) up to the start checkpoint
        sft_total = (sf.get(v["sft_stop_step"], 0.0) if v.get("switch") else max(sf.values())) if sf else 0.0
        fl[v["name"]] = (sf, gf, sft_total)

    fig, eval_axes, train_axes = grid(plt)
    handles = {}
    for ax, (s, m, h) in zip(eval_axes, PANELS + EXTRA):
        base_v = emetric(ev("base", PURE_EVAL), s, m)
        for i, v in enumerate(vs):
            c = v["color"]
            sf, gf, st = fl[v["name"]]
            sw = draw_eval(ax, v, c, s, m, lambda p, sf=sf: sf.get(p.get("step")),
                           lambda p, gf=gf, st=st: st + gf[p["step"]] if p.get("step") in gf else None, None)
            if sw is not None:
                ax.axvline(st, color=c, linewidth=1, linestyle=":", alpha=0.8)
            handles.setdefault(v["label"],
                               Line2D([], [], color=c, linewidth=2, marker=v["marker"], markersize=6, markeredgecolor="white"))
        if base_v is not None:
            ax.axhline(base_v, color=BASE_GRAY, linewidth=1, linestyle=":")
        ax.set_xscale("log")
        style(ax, "cumulative student training FLOPs (log)", ylabel(s, m, h))
        ax.set_title(h, color=INK, fontsize=11, loc="left")
    train = [("critic/score/mean", "reward (share correct, 10-step mean)",
              "GRPO training reward (own prompt pool, temp 1.0)"),
             ("actor/entropy", "entropy (nats/token, 10-step mean)", "GRPO training entropy (rollouts, temp 1.0)")]
    for ax, (key, yl, title) in zip(train_axes, train):
        for i, v in enumerate(vs):
            sf, gf, st = fl[v["name"]]
            xs, ys = train_curve(v.get("rl_dir"), key, by="steps")
            pts = [(st + gf[k], y) for k, y in zip(xs, ys) if k in gf]
            if pts:
                ax.plot(*zip(*pts), color=v["color"], linewidth=2)
                if st:
                    ax.axvline(st, color=v["color"], linewidth=1, linestyle=":", alpha=0.8)
        ax.set_xscale("log")
        style(ax, "cumulative student training FLOPs (log)", yl)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    handles["base model"] = Line2D([], [], color=BASE_GRAY, linewidth=1, linestyle=":")
    handles.update(style_handles(Line2D))
    handles["GRPO starts (all SFT FLOPs spent)"] = Line2D([], [], color=INK2, linewidth=1, linestyle=":")
    fig.suptitle(f"Score vs. student training FLOPs, by SFT/GRPO allocation ({MODEL}, $500)", color=INK,
                 fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.952, f"Estimated model FLOPs of the student only (teacher trace generation not counted): "
             f"N = {a['N'] / 1e9:.2f}B matmul params;\nSFT 6N per token, GRPO 10N per token (rollout + log-prob + update), "
             "plus causal attention. GRPO points include all SFT FLOPs spent before them (incl. steps after the SFT best checkpoint).", color=INK2, fontsize=9, ha="left")
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(REP / "all_metrics_vs_flops.png")
    plt.close(fig)
    return {v["name"]: {"sft_flops": fl[v["name"]][2], "grpo_flops": max(fl[v["name"]][1].values()) if fl[v["name"]][1] else 0.0}
            for v in vs}


# val re-evaluated at the GRPO rollout sampling (temp 1.0, top_p 1.0; scripts/run_transition_analysis.sh stage 1),
# for every run's checkpoints listed by src/transition_ckpts.py temp1 (pure runs included, stored under this EXP)
TEMP1 = EVAL / "temp1.0"
TEMP_COLS = [("val", "mean@8", "Val mean@8"), ("val", "pass@8", "Val pass@8"),
             ("val", "mean_response_tokens", "Val mean response length (tokens)"),
             ("val", "terminated", "Val finished before 8,192-token cap")]


TEMP1_BENCH = EVAL / "temp1.0_bench"   # benchmarks (math500, aime, amc) at temp 1.0 on final checkpoints


def ev1(tag):
    """temp-1.0 summary of a checkpoint: val from TEMP1 merged with the benchmarks from TEMP1_BENCH."""
    a, b = ev(tag, TEMP1), ev(tag, TEMP1_BENCH)
    if not (a or b):
        return None
    return {"sets": {**((b or {}).get("sets") or {}), **((a or {}).get("sets") or {})}}


def plots_final_temp1(vs):
    """all_metrics_final_vs_sft_fraction_temp1.0.png: all_metrics_final_vs_sft_fraction.png with every final
    checkpoint evaluated at the GRPO rollout sampling (temp 1.0, top_p 1.0); the temp-0.6 values are the gray
    dashed reference line. The base model was not re-evaluated, so its line is the temp-0.6 value."""
    if not TEMP1.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=150)
    for ax, (s, m, h) in zip(axes.flat, COLS):
        base_v = metric(ev("base", PURE_EVAL), s, m)
        main = [v for v in vs if v["final_tag"] and not v.get("switch")]
        p1 = [(v["frac"], metric(ev1(v["final_tag"]), s, m)) for v in main]
        p6 = [(v["frac"], metric(ev(v["final_tag"], v["root"]), s, m)) for v in main]
        p1, p6 = [(x, y) for x, y in p1 if y is not None], [(x, y) for x, y in p6 if y is not None]
        if p6:
            ax.plot(*zip(*p6), color=BASE_GRAY, linewidth=1.2, linestyle="--", marker="o", markersize=5, alpha=0.6,
                    markeredgecolor="white", label="final checkpoint at temp 0.6, top_p 0.95 (reference)")
        if p1:
            ax.plot(*zip(*p1), color=SERIES[0], linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5, label="final checkpoint at temp 1.0, top_p 1.0")
            ref = dict(p6)
            for x, y in p1:   # below the point when the temp-0.6 reference sits above it
                ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -14 if ref.get(x, -1) > y else 8),
                            ha="center", fontsize=8, color=INK2)
        else:
            ax.text(0.5, 0.5, "temp-1.0 evaluation pending", transform=ax.transAxes, ha="center", color=INK2, fontsize=9)
        switch_points(ax, vs, lambda v: metric(ev1(v["final_tag"]), s, m))
        if base_v is not None:
            ax.axhline(base_v, color=BASE_GRAY, linewidth=1, linestyle=":", label="base model (temp 0.6)")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0\n(pure RL)", "0.25", "0.5", "0.75", "1\n(pure SFT)"])
        style(ax, "share of the $500 budget given to SFT", ylabel(s, m, h))
        ax.margins(y=0.15)
        ax.set_title(h, color=INK, fontsize=11, loc="left")
    hs, ls = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(f"Final score vs. SFT share of the budget, evaluated at temp 1.0 ({MODEL}, $500)", color=INK,
                 fontsize=13, x=0.01, ha="left")
    fig.legend(hs, ls, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(REP / "all_metrics_final_vs_sft_fraction_temp1.0.png")
    plt.close(fig)


def plots_temperature(vs):
    """val_temp0.6_vs_temp1.0.png: rows 1-2 = the val panels of all_metrics_vs_cost.png at the evaluation sampling
    (temp 0.6, top_p 0.95) and at the GRPO rollout sampling (temp 1.0, top_p 1.0), shared y per column, only the
    checkpoints evaluated at both; row 3 = final checkpoint vs. SFT share at both temperatures."""
    if not TEMP1.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    both = lambda p: ev(p["tag"], TEMP1) is not None
    sub = []
    for v in vs:   # restrict each run to checkpoints evaluated at temp 1.0 so the two rows show the same points
        w = dict(v, rl_pts=[p for p in v["rl_pts"] if both(p)], sft_idx=[p for p in v.get("sft_idx", []) if both(p)])
        if v.get("sft_best") and not both(v["sft_best"]):
            w["sft_best"] = None
        sub.append(w)
    fig, axes = plt.subplots(3, 4, figsize=(20, 13.5), dpi=150)
    usd = lambda p: p.get("cum_usd")
    handles = {}
    rows = [("temp 0.6, top_p 0.95 (evaluation setting)", None), ("temp 1.0, top_p 1.0 (GRPO rollout setting)", TEMP1)]
    for r, (lab, root) in enumerate(rows):
        for ax, (s, m, h) in zip(axes[r], TEMP_COLS):
            for i, v in enumerate(sub):
                c = v["color"]
                if v["frac"] == 0.0:       # pure RL: only its final checkpoint was re-evaluated -> single point
                    t = v["final_tag"]
                    yv = emetric(ev(t, root or v["root"]), s, m) if t else None
                    x = v["rl_pts"][-1]["cum_usd"] if v["rl_pts"] else None
                    if yv is not None and x is not None:
                        ax.plot([x], [yv], marker="s", markersize=8, color=c, markeredgecolor="white", linestyle="none")
                elif v["frac"] == 1.0:     # pure SFT: best checkpoint only
                    b = v.get("sft_best")
                    yv = emetric(ev(b["tag"], root or v["root"]), s, m) if b else None
                    if yv is not None:
                        ax.plot([b["cum_usd"]], [yv], marker="s", markersize=8, color=c, markeredgecolor="white", linestyle="none")
                else:
                    draw_eval(ax, v, c, s, m, usd, usd, None, root=root)
                handles.setdefault(v["label"],
                                   Line2D([], [], color=c, linewidth=2, marker=v["marker"], markersize=6, markeredgecolor="white"))
            style(ax, "cumulative spend ($, traces + training GPU)", ylabel(s, m, h))
            ax.set_title(f"{h}\n{lab}", color=INK, fontsize=10, loc="left")
    for c in range(4):
        lo = min(axes[0, c].get_ylim()[0], axes[1, c].get_ylim()[0])
        hi = max(axes[0, c].get_ylim()[1], axes[1, c].get_ylim()[1])
        axes[0, c].set_ylim(lo, hi), axes[1, c].set_ylim(lo, hi)
    # neutral inks (not run colors): temp 0.6 = gray dashed circles, temp 1.0 = black solid squares
    tsty = [("temp 0.6", dict(color=BASE_GRAY, linestyle="--", marker="o")), ("temp 1.0", dict(color=INK, linestyle="-", marker="s"))]
    for ax, (s, m, h) in zip(axes[2], TEMP_COLS):
        ser = []
        for (lab, root), (tl, kw) in zip(rows, tsty):
            pts = [(v["frac"], emetric(ev(v["final_tag"], root or v["root"]), s, m)) for v in vs
                   if v["final_tag"] and not v.get("switch")]
            ser.append([(x, y) for x, y in pts if y is not None])
            if ser[-1]:
                ln, = ax.plot(*zip(*ser[-1]), linewidth=2, markersize=7, markeredgecolor="white", markeredgewidth=1.5, **kw)
                handles.setdefault(f"final checkpoint at {tl} (bottom row)", ln)
        other = [dict(b) for b in ser[::-1]]
        for pts, oth in zip(ser, other):   # the higher of the two values at each share is labelled above, the lower below
            for x, y in pts:
                up = y >= oth.get(x, float("-inf"))
                ax.annotate(f"{y:.3f}" if y < 10 else f"{y:.0f}", (x, y), textcoords="offset points",
                            xytext=(0, 7 if up else -13), ha="center", fontsize=8, color=INK2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0\n(pure RL)", "0.25", "0.5", "0.75", "1\n(pure SFT)"])
        style(ax, "share of the $500 budget given to SFT", ylabel(s, m, h))
        ax.margins(y=0.15)
        ax.set_title(f"Final {h[0].lower() + h[1:]} vs. SFT share", color=INK, fontsize=10, loc="left")
    handles.update(style_handles(Line2D))
    handles["pure RL final / pure SFT best (only checkpoint re-evaluated)"] = Line2D(
        [], [], color=INK2, marker="s", markersize=7, markeredgecolor="white", linestyle="none")
    fig.suptitle(f"Val at evaluation vs. GRPO rollout sampling temperature ({MODEL}, $500)", color=INK, fontsize=13,
                 x=0.01, ha="left")
    fig.text(0.01, 0.962, "Rows 1-2 show the same checkpoints (those re-evaluated at temp 1.0) with a shared y-axis per "
             "column. 100 val problems x 8 samples, max 8,192 tokens.", color=INK2, fontsize=9, ha="left")
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=4, frameon=False, fontsize=9,
               labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.075, 1, 0.955))
    fig.savefig(REP / "val_temp0.6_vs_temp1.0.png")
    plt.close(fig)


if __name__ == "__main__":
    REP.mkdir(parents=True, exist_ok=True)
    vs = variants()
    table(vs)
    plots(vs)
    plots_steps(vs)
    plots_temperature(vs)
    plots_final_temp1(vs)
    for k, f in plots_flops(vs).items():
        print(f"FLOPs {k}: SFT {f['sft_flops']:.3g}, GRPO {f['grpo_flops']:.3g}")
