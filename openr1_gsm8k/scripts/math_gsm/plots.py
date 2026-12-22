#!/usr/bin/env python
"""Three figures for the math-gsm arm.

    PYTHONPATH=src python scripts/math_gsm/plots.py

  1  math_gsm_signals_vs_step.png   how each signal moves along the dose axis, 3 seeds
  2  math_gsm_rho_families.png      |rho| vs post-RL: uncertainty vs UMPIRE vs pass@k
  3  math_gsm_selection.png         where each rule's argmax lands on the target curve

Palette is the validated 3-slot categorical set (blue/orange/aqua); every series is
direct-labelled, which is also the required relief for the aqua's sub-3:1 contrast.
UMPIRE uses the fitted pooled alpha throughout (at alpha=1 the composite is 66-85%
log-det by magnitude and does not test the composite at all), so the figures drop the
qualifier from the labels.

k-INDEPENDENT metrics carry no @k. Measured on this data, the value moves across
k = 1..64 by only 1.2% (tail_mass), 1.9% (predictive_entropy), 3.2% (quadratic_entropy)
and 3.5% (token_entropy) of its own dose-axis range -- they are means over samples of a
per-sample quantity, so subsampling adds estimator noise and nothing else. They are
reported at k=64, i.e. all samples. logdet_term, umpire, pass@k, grad_available_frac and
mean_reward_std move 146-414% and keep their @k.
"""
from __future__ import annotations

import json, statistics as st, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from make_matrix import collect, spearman
from transfer import targets, SEEDS, G, META

# Arm-scoped so a 1.7B run cannot silently overwrite the 0.6B figures; ARM comes from
# transfer.py, which reads GSM_ARM, so output location and input tree can never disagree.
from transfer import ARM as _ARM
OUT = (Path(__file__).resolve().parents[2] /
       ("results_updated" if _ARM == "06b" else "results_updated_17b"))

# Which frozen prompt set the figures describe. Set by main() before each pass; both
# corpora are 64 held-out prompts with the same system message but ZERO shared user
# prompts (RL = math_tulu_grade, SFT = gsm8k_orig).
CORPUS = {"sub": "gen", "tag": "rldata", "label": "RL-data prompts"}

# Which benchmarks the post-RL target averages. GSM8K test shares its distribution with
# the SFT train/val splits, so a run with it excluded checks that no signal is scoring
# on distributional overlap rather than on RL prediction.
TARGET = {"exclude": (), "dir": "", "note": ""}


def _out(name):
    d = OUT / TARGET["dir"] if TARGET["dir"] else OUT
    d.mkdir(parents=True, exist_ok=True)
    return d / f"math_gsm_{CORPUS['tag']}_{name}.png"
C = {"seed1": "#2a78d6", "seed2": "#eb6834", "seed3": "#1baf7a"}
FAM = {"pass@k": "#1baf7a", "UMPIRE@k": "#eb6834",
       "other uncertainty signals": "#2a78d6", "SFT losses": "#4a3aa7"}
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dedddA"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "grid.color": GRID, "grid.linewidth": 0.6,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "600",
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
})


def onset(pr, doses):
    """First dose where the 3-seed-mean post-RL reaches 95% of its full range.

    Marks the end of the ramp. This used to be hardcoded to ck68, which was derived from
    the 0.6B arm; on the 1.7B the ramp is over by ck33, so a fixed line sat 8 checkpoints
    into the plateau and implied a transition that had already happened. The rule
    reproduces ck68 exactly for the 0.6B, so that arm's figures are unchanged.
    """
    t = {d: st.mean([pr[s][d] for s in SEEDS]) for d in doses}
    lo, hi = min(t.values()), max(t.values())
    if hi - lo <= 0:
        return doses[0]
    return next(d for d in doses if (t[d] - lo) / (hi - lo) >= 0.95)


def p00_target():
    """(post-RL, post-SFT) of the raw base model, or None if this arm has no such run.

    The 0.6B arm has a real GRPO run on the un-finetuned base, which is what lets p00 join
    the correlations as a 21st dose. The 1.7B arm does NOT -- the HF repo carries
    merged/gsm8k-qwen3-06b/base/RL-metrics.json and no 1.7B counterpart. This used to be a
    hardcoded 0.6B path, which under GSM_ARM=17b would have silently anchored p00 to the
    WRONG MODEL's score. Returning None makes every p00-dependent figure skip the point
    instead of inventing it.
    """
    f = META / "base-RL-metrics.json"
    if not f.exists():
        return None
    import json as _json
    base = _json.loads(f.read_text())
    sub = lambda blk: (sum(b["value"] for n, b in blk["benchmarks"].items()
                           if n not in TARGET["exclude"])
                       / len([n for n in blk["benchmarks"] if n not in TARGET["exclude"]]))
    return sub(base["post_rl_step_1000"]), sub(base["pre_rl"])


def load():
    pr, ps = targets(TARGET["exclude"])
    sub = CORPUS["sub"]
    gen = {"seed1": G / sub, "seed2": G / f"seed2/{sub}", "seed3": G / f"seed3/{sub}"}
    raw = {s: collect(gen[s]) for s in SEEDS}
    # p00 is the raw base model + chat template -- no adapter, so it is identical for
    # every SFT seed and was probed once (under seed1). It carries ONE run, hence no
    # band, and it is excluded from every correlation: it holds ~82% of the leverage in
    # a linear fit, which would turn any rho into "did SFT happen at all".
    P00 = raw["seed1"].get("p00")
    per = {s: {k: v for k, v in raw[s].items() if k != "p00"} for s in SEEDS}
    fits = {s: json.loads((gen[s] / "curves/alpha_fit.json").read_text())["fits"] for s in SEEDS}
    doses = sorted(set.intersection(*(set(per[s]) & set(pr[s]) for s in SEEDS)),
                   key=lambda d: int(d[2:]))
    # train_loss / validation_loss come from the author's SFT-metrics, not from our probe,
    # so they are identical for both corpora -- validation_loss IS the paper's
    # "generalization loss on the validation set of the SFT data".
    import json as _j
    meta = META                       # arm-scoped; a hardcoded 06b path here silently
    LOSS = {"train_loss": {}, "validation_loss": {}}   # plotted the 0.6B losses for 1.7B
    for i, sd in enumerate(SEEDS, 1):
        hp = _j.loads((meta / f"seed{i}-SFT-metrics.json").read_text())["held-out performance"]
        for key in LOSS:
            LOSS[key][sd] = {f"ck{e['step']}": e[key] for e in hp.values() if key in e}
    return pr, ps, per, fits, doses, P00, LOSS


def umpire_fit(fits, k):
    key = f"full_with_prompt@{k}"
    if not all(key in fits[s] for s in SEEDS): return None
    return {s: fits[s][key]["umpire_pooled"] for s in SEEDS}


def fig1(pr, ps, per, fits, doses, P00=None, with_p00=False, LOSS=None):
    """Dose curves, every line a 3-seed mean with a +-1 std band.

    with_p00=True prepends p00 (the raw base model, step 0) to each LINE. Its band is not
    extended over it: p00 was probed once and has one GRPO run, so it has no seed spread
    to draw. The line therefore connects a 3-seed mean to a 1-run point at its left end.

    Rows 1-2 are the k-INDEPENDENT signals (each a mean over samples, so k changes only
    the estimator's variance -- reported at k=64). Row 3 is the k-DEPENDENT families,
    one line per k on a validated single-hue ordinal ramp, each line also a 3-seed mean.
    """
    x = [int(d[2:]) for d in doses]
    _ons = int(onset(pr, doses)[2:])          # end of the ramp, per arm (was hardcoded 68)
    KS = (2, 4, 8, 16, 64)
    RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
    col = lambda c: {s: {d: per[s][d][c] for d in doses} for s in SEEDS}
    _pt = p00_target()
    if with_p00 and _pt is None:
        print("  skip signals_vs_step_with_p00: arm has no base-model RL run")
        return None
    P00V = {"post-RL   (the target)": _pt[0]} if _pt else {}
    if P00 and _pt:
        for lbl, c in (("terminated_frac", "terminated_frac"), ("first_gen_nll", "first_gen_nll"),
                       ("first_gen_mean_len", "first_gen_mean_len"), ("tail_mass", "tail_mass@64"),
                       ("token_entropy", "token_entropy@64"),
                       ("predictive_entropy", "predictive_entropy@64"),
                       ("quadratic_entropy", "quadratic_entropy@64")):
            if c in P00: P00V[lbl] = P00[c]
    L = LOSS or {"train_loss": {}, "validation_loss": {}}
    band = [
        ("post-RL   (the target)", {s: {d: pr[s][d] for d in doses} for s in SEEDS}),
        ("train_loss", L["train_loss"]),
        ("validation_loss", L["validation_loss"]),
        ("terminated_frac", col("terminated_frac")),
        ("first_gen_nll", col("first_gen_nll")),
        ("first_gen_mean_len", col("first_gen_mean_len")),
        ("tail_mass", col("tail_mass@64")),
        ("token_entropy", col("token_entropy@64")),
        ("predictive_entropy", col("predictive_entropy@64")),
        ("quadratic_entropy", col("quadratic_entropy@64")),
    ]
    band = [(t, ser) for t, ser in band if ser]
    kpanels = [("logdet_term@k", "logdet", "center right", 1),
               ("UMPIRE@k", "umpire", "center right", 1),
               ("grad_available@k", "grad", "lower right", 2),
               ("pass@k", "pass", "lower right", 2)]

    fig, axes = plt.subplots(3, 5, figsize=(20.4, 10.6))
    A = axes.ravel()
    for ax, (title, ser) in zip(A, band):
        m = [st.mean([ser[s][d] for s in SEEDS]) for d in doses]
        sd = [st.stdev([ser[s][d] for s in SEEDS]) for d in doses]
        # band covers the SFT doses only -- p00 is a single run and has no seed spread
        ax.fill_between(x, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)],
                        color="#2a78d6", alpha=0.16, lw=0, zorder=2)
        lx, ly = x, m
        if with_p00 and title in P00V:
            lx, ly = [0] + list(x), [P00V[title]] + list(m)
        ax.plot(lx, ly, color="#2a78d6", marker="o", markersize=5.2,
                markeredgewidth=1.1, markeredgecolor=SURF, zorder=3)
        ax.set_title(title, loc="left", color=INK)
    for ax, (title, fam, legloc, ncol) in zip(A[len(band):], kpanels):
        for c, k in zip(RAMP, KS):
            if fam == "umpire":
                ser = umpire_fit(fits, k)
            elif fam == "logdet":
                key = f"full_with_prompt@{k}"
                ser = ({s: fits[s][key]["logdet_term"] for s in SEEDS}
                       if all(key in fits[s] for s in SEEDS) else None)
            else:
                stem = "pass" if fam == "pass" else "grad_available_frac"
                ser = col(f"{stem}@{k}")
            if ser is None: continue
            y = [st.mean([ser[s][d] for s in SEEDS]) for d in doses]
            e = [st.stdev([ser[s][d] for s in SEEDS]) for d in doses]
            ax.fill_between(x, [a - b for a, b in zip(y, e)], [a + b for a, b in zip(y, e)],
                            color=c, alpha=0.18, lw=0, zorder=2)
            ax.plot(x, y, color=c, marker="o", markersize=4.0, markeredgewidth=0.9,
                    markeredgecolor=SURF, label=f"k={k}", zorder=3)
            if with_p00:
                pv = (fits["seed1"][f"full_with_prompt@{k}"][
                          "umpire_pooled" if fam == "umpire" else "logdet_term"].get("p00")
                      if fam in ("umpire", "logdet")
                      else (P00 or {}).get(f"{'pass' if fam == 'pass' else 'grad_available_frac'}@{k}"))
                if pv is not None:
                    ax.plot([0, x[0]], [pv, y[0]], color=c, marker="o", markersize=4.0,
                            markeredgewidth=0.9, markeredgecolor=SURF, zorder=3)
        ax.set_title(title, loc="left", color=INK)
        ax.legend(frameon=False, fontsize=7, loc=legloc, labelspacing=0.35,
                  handlelength=1.4, borderpad=0.4, ncol=ncol, columnspacing=1.2,
                  handletextpad=0.5)
    for ax in A[len(band) + len(kpanels):]:
        ax.axis("off")
    for i, ax in enumerate(A[:len(band) + len(kpanels)]):
        ax.axvline(_ons, color=INK2, lw=1.2, ls=(0, (4, 3)), alpha=0.75, zorder=1)
        if i == 0:
            ax.annotate(f"ck{_ons}", (_ons, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(4, -11), textcoords="offset points",
                        fontsize=8, color=INK2, weight="600")

        ax.grid(axis="y", zorder=0)
        ax.set_xlim(-9 if with_p00 else 5, 240)
        # every checkpoint named, in place of the numeric step axis
        ticks = ([0] if with_p00 else []) + list(x)
        labels = (["p00"] if with_p00 else []) + [d for d in doses]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=55, ha="right", rotation_mode="anchor",
                           fontsize=6.0)
        ax.tick_params(length=0, pad=1.0)
    for ax in A[len(band) + len(kpanels) - 5:len(band) + len(kpanels)]:
        ax.set_xlabel("SFT checkpoint", labelpad=2)
    fig.suptitle(f"Signals along the SFT dose axis  ({CORPUS['label']}){TARGET['note']}", x=0.004, y=0.985, ha="left",
                 fontsize=13.5, weight="700", color=INK)
    fig.text(0.004, 0.958, "line = mean over the 3 SFT seeds, band = ± 1 std across them.   "
             + ("the line starts at p00, the raw base model (one run, so the band does "
                "not cover it).   " if with_p00 else "")
             + f"dashed line = ck{_ons}, where post-RL first reaches 95% of its range.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    p = _out("signals_vs_step_with_p00" if with_p00 else "signals_vs_step")
    fig.savefig(p, dpi=170); plt.close(fig)
    return p


def fig2(pr, ps, per, fits, doses, LOSS=None):
    rows = []
    for k in (1, 2, 4, 8, 16, 32, 64):
        u = umpire_fit(fits, k)
        if u: rows.append((f"UMPIRE@{k}", "UMPIRE@k", u))
        rows.append((f"pass@{k}", "pass@k", {s: {d: per[s][d][f"pass@{k}"] for d in doses} for s in SEEDS}))
    # k-independent metrics: no @k, evaluated at k=64 (all samples, least estimator noise)
    for nm, col in (("tail_mass", "tail_mass@64"), ("predictive_entropy", "predictive_entropy@64"),
                    ("token_entropy", "token_entropy@64"), ("quadratic_entropy", "quadratic_entropy@64"),
                    ("terminated_frac", "terminated_frac"), ("first_gen_nll", "first_gen_nll")):
        rows.append((nm, "other uncertainty signals", {s: {d: per[s][d][col] for d in doses} for s in SEEDS}))
    for nm in ("train_loss", "validation_loss"):
        if (LOSS or {}).get(nm):
            rows.append((nm, "SFT losses", LOSS[nm]))
    out = []
    for nm, fam, ser in rows:
        a = [abs(spearman([ser[s][d] for d in doses], [pr[s][d] for d in doses])) for s in SEEDS]
        out.append((nm, fam, st.mean(a), min(a), max(a)))
    out.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(8.8, 7.4))
    for i, (nm, fam, m, lo, hi) in enumerate(out):
        ax.plot([lo, hi], [i, i], color=FAM[fam], lw=2, alpha=0.42, solid_capstyle="round", zorder=2)
        ax.plot([m], [i], "o", color=FAM[fam], markersize=8, markeredgewidth=0, zorder=3)
        ax.annotate(f"{m:.3f}", (hi, i), xytext=(7, 0), textcoords="offset points",
                    fontsize=8, color=INK2, va="center")
    ax.set_yticks(range(len(out)))
    ax.set_yticklabels([r[0] for r in out], fontsize=8.5)
    ax.set_xlabel("|Spearman| vs post-RL      bar = min-max across seeds")
    # Data-driven, not a hardcoded window: the 0.6B lands in 0.3-0.7 but the 1.7B runs
    # 0.07-0.36, and a fixed left edge of 0.15 silently clipped every dot below it -- three
    # UMPIRE rows rendered as an empty line with no marker and no value label at all.
    _lo = min(r[3] for r in out); _hi = max(r[4] for r in out)
    _pad = 0.06 * max(_hi - _lo, 0.05)
    ax.grid(axis="x", zorder=0); ax.tick_params(length=0)
    ax.set_xlim(max(0.0, _lo - _pad), _hi + 5.2 * _pad)
    seen = []
    for nm, fam, *_ in out:
        if fam not in seen: seen.append(fam)
    ax.legend(handles=[plt.Line2D([], [], color=FAM[f], marker="o", lw=2, markersize=8,
                                  markeredgewidth=0, label=f) for f in FAM],
              loc="lower right", frameon=False, fontsize=8.5)
    fig.suptitle(f"|Spearman| vs post-RL  ({CORPUS['label']}){TARGET['note']}", x=0.006, ha="left",
                 fontsize=13.5, weight="700", color=INK)
    fig.text(0.006, 0.938, "dot = mean of 3 SFT seeds", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    p = _out("rho_families"); fig.savefig(p, dpi=170); plt.close(fig)
    return p


def fig2_plateau(pr, ps, per, fits, doses, LOSS=None):
    """Same chart, but computed on the PLATEAU ONLY -- ck68 and later.

    Every earlier figure includes ck11-ck57, where the model is still learning to
    terminate and every signal moves by most of its range. A correlation over the full
    axis therefore mostly measures "has SFT taken hold", which is not the decision the
    study is about. Restricting to ck68+ asks the harder question: inside the region
    where a practitioner would actually be choosing, does any signal rank checkpoints?

    n drops from 20 to 15, so |rho| would need to be ~0.52 to clear p<0.05 for a single
    predictor -- worth remembering before reading anything into a mid-table value.
    """
    plat = [d for d in doses if int(d[2:]) >= 68]
    col = lambda c: {s: {d: per[s][d][c] for d in plat} for s in SEEDS}
    rows = []
    for k in (1, 2, 4, 8, 16, 32, 64):
        key = f"full_with_prompt@{k}"
        # k=1 is skipped: the fitted alpha is 0 there and the log-det is degenerate, so
        # UMPIRE@1 is identically quadratic_entropy, which is already its own row.
        if k > 1 and all(key in fits[s] for s in SEEDS):
            rows.append((f"UMPIRE@{k}", "UMPIRE@k",
                         {s: fits[s][key]["umpire_pooled"] for s in SEEDS}))
        rows.append((f"pass@{k}", "pass@k", col(f"pass@{k}")))
    for nm, c in (("tail_mass", "tail_mass@64"), ("predictive_entropy", "predictive_entropy@64"),
                  ("token_entropy", "token_entropy@64"), ("quadratic_entropy", "quadratic_entropy@64"),
                  ("terminated_frac", "terminated_frac"), ("first_gen_nll", "first_gen_nll")):
        rows.append((nm, "other uncertainty signals", col(c)))
    rows.append(("post-SFT benchmark", "other uncertainty signals", {s: ps[s] for s in SEEDS}))
    for nm in ("train_loss", "validation_loss"):
        if (LOSS or {}).get(nm):
            rows.append((nm, "SFT losses", LOSS[nm]))

    out = []
    for nm, fam, ser in rows:
        a = []
        for s in SEEDS:
            r = spearman([ser[s][d] for d in plat], [pr[s][d] for d in plat])
            if r is None: break
            a.append(abs(r))
        if len(a) == len(SEEDS):
            out.append((nm, fam, st.mean(a), min(a), max(a)))
    out.sort(key=lambda r: r[2])

    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    for i, (nm, fam, m, lo, hi) in enumerate(out):
        ax.plot([lo, hi], [i, i], color=FAM[fam], lw=2, alpha=0.42,
                solid_capstyle="round", zorder=2)
        ax.plot([m], [i], "o", color=FAM[fam], markersize=8, markeredgewidth=0, zorder=3)
        ax.annotate(f"{m:.3f}", (hi, i), xytext=(7, 0), textcoords="offset points",
                    fontsize=8, color=INK2, va="center")
    ax.set_yticks(range(len(out)))
    ax.set_yticklabels([r[0] for r in out], fontsize=8.5)
    ax.set_xlabel("|Spearman| vs post-RL      bar = min-max across seeds")
    ax.grid(axis="x", zorder=0); ax.tick_params(length=0); ax.set_xlim(0, 0.72)
    ax.legend(handles=[plt.Line2D([], [], color=FAM[f], marker="o", lw=2, markersize=8,
                                  markeredgewidth=0, label=f) for f in FAM],
              loc="lower right", frameon=False, fontsize=8.5)
    fig.suptitle(f"|Spearman| vs post-RL, plateau only  ({CORPUS['label']}){TARGET['note']}", x=0.006, ha="left",
                 fontsize=13.5, weight="700", color=INK)
    fig.text(0.006, 0.938, f"ck68 onward only ({len(plat)} of {len(doses)} checkpoints); "
             "dot = mean of 3 SFT seeds", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    p = _out("rho_families_plateau"); fig.savefig(p, dpi=170); plt.close(fig)
    return p


def fig2_p00(pr, ps, per, fits, doses, P00, LOSS=None):
    """Same as fig2 but WITH p00 in every correlation, and the no-p00 value marked.

    p00 is the raw base model: probed once (it is seed-independent) and carrying a single
    GRPO run, so the SAME (signal, target) point is appended to all three seeds. That is
    legitimate -- it is literally the same model and the same RL run for every seed -- but
    it means the three per-seed correlations share one of their 21 points.

    The hollow marker is the 20-SFT value from the main figure. The gap between the two is
    what p00 buys, and it is positive for every signal because p00 ranks last on the target
    AND last on every signal, adding one guaranteed-correct pair regardless of what the
    metric does with the other 20.
    """
    _pt = p00_target()
    if _pt is None:
        print(f"  skip {_out('x').name}: arm has no base-model RL run (no p00 target)")
        return None
    p00_rl, p00_sft = _pt
    col = lambda c: {s: {d: per[s][d][c] for d in doses} for s in SEEDS}

    rows = []
    for k in (1, 2, 4, 8, 16, 32, 64):
        key = f"full_with_prompt@{k}"
        if all(key in fits[s] for s in SEEDS):
            rows.append((f"UMPIRE@{k}", "UMPIRE@k",
                         {s: fits[s][key]["umpire_pooled"] for s in SEEDS},
                         fits["seed1"][key]["umpire_pooled"].get("p00")))
        rows.append((f"pass@{k}", "pass@k", col(f"pass@{k}"), (P00 or {}).get(f"pass@{k}")))
    for nm, c in (("tail_mass", "tail_mass@64"), ("predictive_entropy", "predictive_entropy@64"),
                  ("token_entropy", "token_entropy@64"), ("quadratic_entropy", "quadratic_entropy@64"),
                  ("terminated_frac", "terminated_frac"), ("first_gen_nll", "first_gen_nll")):
        rows.append((nm, "other uncertainty signals", col(c), (P00 or {}).get(c)))
    # train/val loss have no p00 value -- the base model was never SFT-trained. They are
    # still shown, but computed over the 20 SFT doses ONLY, and the row label says so:
    # every other row here uses 21 points, and p00 is the point that lifts them all.
    rows.append(("post-SFT benchmark", "other uncertainty signals",
                 {s: ps[s] for s in SEEDS}, p00_sft))

    for nm in ("train_loss", "validation_loss"):
        if (LOSS or {}).get(nm):
            rows.append((f"{nm}  (20 doses, no p00)", "SFT losses", LOSS[nm], None))

    out = []
    for nm, fam, ser, pv in rows:
        a0, a1 = [], []
        for s in SEEDS:
            y = [pr[s][d] for d in doses]; x = [ser[s][d] for d in doses]
            a0.append(abs(spearman(x, y)))
            if pv is not None:
                a1.append(abs(spearman([pv] + x, [p00_rl] + y)))
        vals = a1 if pv is not None else a0          # no p00 -> report the 20-dose value
        out.append((nm, fam, st.mean(vals), min(vals), max(vals), st.mean(a0)))
    out.sort(key=lambda r: r[2])

    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    for i, (nm, fam, m, lo, hi, m0) in enumerate(out):
        ax.plot([lo, hi], [i, i], color=FAM[fam], lw=2, alpha=0.42,
                solid_capstyle="round", zorder=2)
        ax.plot([m], [i], "o", color=FAM[fam], markersize=8, markeredgewidth=0, zorder=4)
        ax.annotate(f"{m:.3f}", (hi, i), xytext=(7, 0), textcoords="offset points",
                    fontsize=8, color=INK2, va="center")
    ax.set_yticks(range(len(out)))
    ax.set_yticklabels([r[0] for r in out], fontsize=8.5)
    ax.set_xlabel("|Spearman| vs post-RL      bar = min-max across seeds")
    # Data-driven, not a hardcoded window: the 0.6B lands in 0.3-0.7 but the 1.7B runs
    # 0.07-0.36, and a fixed left edge of 0.15 silently clipped every dot below it -- three
    # UMPIRE rows rendered as an empty line with no marker and no value label at all.
    _lo = min(r[3] for r in out); _hi = max(r[4] for r in out)
    _pad = 0.06 * max(_hi - _lo, 0.05)
    ax.grid(axis="x", zorder=0); ax.tick_params(length=0)
    ax.set_xlim(max(0.0, _lo - _pad), _hi + 5.2 * _pad)
    ax.legend(handles=[plt.Line2D([], [], color=FAM[f], marker="o", lw=2, markersize=8,
                                  markeredgewidth=0, label=f) for f in FAM],
              loc="upper left", frameon=False, fontsize=8.5)
    fig.suptitle(f"|Spearman| vs post-RL, p00 included  ({CORPUS['label']}){TARGET['note']}", x=0.006, ha="left",
                 fontsize=13.5, weight="700", color=INK)
    fig.text(0.006, 0.938, "dot = mean of 3 SFT seeds, over 21 doses incl. p00 "
             "(the raw base model)", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    p = _out("rho_families_with_p00"); fig.savefig(p, dpi=170); plt.close(fig)
    return p


def fig3(pr, ps, per, fits, doses, LOSS=None):
    """Where each family's representative points, on the 3-seed-mean post-RL curve.

    k=64 for the k-dependent families -- NOT the k with the best mean |rho|. Picking by
    correlation selects UMPIRE@2 (mean |rho| 0.486, the family's highest), but only one
    of the three seeds individually picks its checkpoint: per-seed ranks are 4/15/13, an
    expected single-run rank of 10.7 of 20, worse than taking the last checkpoint. At
    k=64 the per-seed ranks are 4/11/4, expected 6.3. k=64 also uses all 64 samples, so
    it needs no subsample draw and is deterministic given the generations.

    `token-llh` collapses tail_mass / token_entropy / predictive_entropy /
    quadratic_entropy: four per-token likelihood summaries with the same curve shape and
    knee, scoring 0.478-0.487, and picking ck193 on 10 of 12 (signal, seed) trials. One
    signal, not four; the representative is the highest-|rho| member.
    """
    x = [int(d[2:]) for d in doses]
    mt = {d: st.mean([pr[s][d] for s in SEEDS]) for d in doses}
    sd = {d: st.stdev([pr[s][d] for s in SEEDS]) for d in doses}
    within = st.mean(sd.values())
    order = sorted(doses, key=lambda d: -mt[d])
    col = lambda c: {s: {d: per[s][d][c] for d in doses} for s in SEEDS}

    def rho_mean(ser):
        a = [abs(spearman([ser[s][d] for d in doses], [pr[s][d] for d in doses]))
             for s in SEEDS]
        return st.mean(a)

    def best_of(cands, how):
        """Pick the family member with the highest mean |rho| across seeds."""
        scored = [(nm, ser, rho_mean(ser)) for nm, ser in cands if ser is not None]
        nm, ser, r = max(scored, key=lambda t: t[2])
        return nm, ser, r, how

    FAMS = [
        best_of([("pass@64", col("pass@64"))], "max"),
        best_of([("UMPIRE@64", umpire_fit(fits, 64))], "min"),
        best_of([(n, col(c)) for n, c in (("tail_mass", "tail_mass@64"),
                                          ("token_entropy", "token_entropy@64"),
                                          ("predictive_entropy", "predictive_entropy@64"),
                                          ("quadratic_entropy", "quadratic_entropy@64"))], "min"),
        best_of([("terminated_frac", col("terminated_frac")),
                 ("first_gen_nll", col("first_gen_nll")),
                 ("first_gen_mean_len", col("first_gen_mean_len"))], None),
    ]
    LABEL = ["pass@k", "UMPIRE@k", "token-llh", "other signals"]
    COLOR = ["#1baf7a", "#eb6834", "#2a78d6", "#4a3aa7"]
    DIRN = ["max", "min", "min", None]
    if (LOSS or {}).get("validation_loss"):
        FAMS.append(best_of([(n, LOSS[n]) for n in ("train_loss", "validation_loss")
                             if LOSS.get(n)], "min"))
        LABEL.append("SFT losses"); COLOR.append("#e34948"); DIRN.append("min")

    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    # Neutral backdrop: the curve is context, the coloured dots are the content. Drawn
    # in ink rather than a series hue so no family collides with it.
    ax.fill_between(x, [mt[d] - sd[d] for d in doses], [mt[d] + sd[d] for d in doses],
                    color=INK2, alpha=0.13, lw=0, zorder=1)
    ax.plot(x, [mt[d] for d in doses], color=INK2, lw=2.0, alpha=0.85, zorder=3)
    bo = order[0]
    ax.plot([int(bo[2:])], [mt[bo]], "*", color=INK, markersize=15, zorder=6)
    ax.annotate(f"oracle {bo}", (int(bo[2:]), mt[bo]), xytext=(0, 13),
                textcoords="offset points", ha="center", fontsize=8.5,
                weight="700", color=INK)

    # Resolve the picks first: families frequently choose the SAME checkpoint, and drawn
    # at identical coordinates all but the last one is invisible -- the figure then shows
    # three dots for five families. Coincident picks are fanned symmetrically in x; the
    # legend still names the exact checkpoint.
    picked = []
    for (nm, ser, r, _), lab, c, how in zip(FAMS, LABEL, COLOR, DIRN):
        if how is None:                       # direction differs per member of this group
            how = "max" if nm == "terminated_frac" else "min"
        avg = {d: st.mean([ser[s][d] for s in SEEDS]) for d in doses}
        pick = (max if how == "max" else min)(doses, key=lambda d: avg[d])
        picked.append([lab, nm, pick, c, r])
    from collections import Counter
    n_at = Counter(q[2] for q in picked)
    seen = Counter()
    # The oracle star already occupies its checkpoint, so a family that picks the oracle
    # must be fanned too -- otherwise its dot hides under the star and the figure shows
    # one fewer family than the legend lists.
    if bo in n_at:
        n_at[bo] += 1
        seen[bo] = 1
    legend_rows = []
    for lab, nm, pick, c, r in picked:
        n, i = n_at[pick], seen[pick]; seen[pick] += 1
        dx = 0.0 if n == 1 else (i - (n - 1) / 2) * 5.0
        ax.plot([int(pick[2:]) + dx], [mt[pick]], "o", color=c, markersize=10,
                markeredgewidth=1.8, markeredgecolor=SURF, zorder=5)
        legend_rows.append((lab, nm, pick, order.index(pick) + 1, r, c))

    legend_rows.sort(key=lambda t: t[3])
    ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=0, markersize=9,
                                  markeredgewidth=0,
                                  label=f"{lab}  ({nm})   ->  {pk} · rank {rk}")
                       for lab, nm, pk, rk, r, c in legend_rows],
              loc="lower right", frameon=False, fontsize=8.5, labelspacing=0.6,
              handletextpad=0.8, borderpad=0.9)
    ax.set_xlabel("SFT step"); ax.set_ylabel("post-RL (3-seed mean)")
    # Limits from the data, not hardcoded: the y-range depends on which benchmarks the
    # target averages, and a fixed window clipped the whole curve off-axis when GSM8K
    # was excluded. Headroom below leaves space for the legend block.
    lo = min(mt[d] - sd[d] for d in doses); hi = max(mt[d] + sd[d] for d in doses)
    span = hi - lo
    ax.set_ylim(lo - 0.80 * span, hi + 0.12 * span); ax.set_xlim(0, 244)
    ax.grid(axis="y", zorder=0); ax.tick_params(length=0)
    ax.set_title(f"Where each family's best signal points  ({CORPUS['label']}){TARGET['note']}", loc="left",
                 fontsize=13, weight="700", color=INK, pad=26)
    ax.annotate("band = ± 1 std across the 3 SFT seeds",
                xy=(0, 1.015), xycoords="axes fraction", fontsize=8.5, color=INK2, va="bottom")
    fig.tight_layout()
    p = _out("selection"); fig.savefig(p, dpi=170); plt.close(fig)
    return p


RHO_KS = (1, 2, 4, 8, 16, 32, 64)


def rho_vs_k_series(per, fits):
    """(k-dependent, k-independent) series builders: name -> (k -> {seed: {dose: value}}).

    Extracted so fig4 and any other consumer read the same series definitions.
    """
    dep = [("pass@k", lambda k: {s: {d: v[f"pass@{k}"] for d, v in per[s].items()} for s in SEEDS}),
           ("grad_available@k", lambda k: {s: {d: v.get(f"grad_available_frac@{k}")
                                               for d, v in per[s].items()} for s in SEEDS}),
           ("UMPIRE@k", lambda k: ({s: fits[s][f"full_with_prompt@{k}"]["umpire_pooled"] for s in SEEDS}
                                   if all(f"full_with_prompt@{k}" in fits[s] for s in SEEDS) else None)),
           ("logdet_term@k", lambda k: ({s: fits[s][f"full_with_prompt@{k}"]["logdet_term"] for s in SEEDS}
                                        if all(f"full_with_prompt@{k}" in fits[s] for s in SEEDS) else None))]
    ind = [(n, (lambda c: (lambda k: {s: {d: v[f"{c}@{k}"] for d, v in per[s].items()}
                                      for s in SEEDS}))(c))
           for n, c in (("tail_mass", "tail_mass"), ("token_entropy", "token_entropy"),
                        ("predictive_entropy", "predictive_entropy"),
                        ("quadratic_entropy", "quadratic_entropy"))]
    return dep, ind


def fig4(pr, ps, per, fits, doses, LOSS=None):
    """|Spearman| vs post-RL as a function of k -- the cost axis.

    k is samples per prompt, so generation cost is linear in it: k=64 costs 64x k=1.
    Two panels because the two groups answer different questions. LEFT are k-DEPENDENT
    metrics, where the quantity itself changes with k. RIGHT are k-INDEPENDENT ones,
    where the population value is fixed and k only buys a less noisy estimate -- so a
    flat line there means k=1 is enough.

    Dashed horizontals are the zero-generation baselines: train_loss and validation_loss
    fall out of the SFT run itself and cost no inference at all.
    """
    KS = list(RHO_KS)
    C = ["#1baf7a", "#eb6834", "#2a78d6", "#4a3aa7"]

    def rho(ser):
        try:
            a = [abs(spearman([ser[s][d] for d in doses], [pr[s][d] for d in doses]))
                 for s in SEEDS]
        except Exception:
            return None
        return st.mean(a) if all(x is not None for x in a) else None

    dep, ind = rho_vs_k_series(per, fits)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), sharey=True)
    # Same numbers the figure draws, dumped alongside it -- these rho-vs-k values exist
    # nowhere else (the matrix CSV is per-dose, not per-k-aggregated), so without this
    # the plot is the only record of them.
    csv = [("group", "signal", *[f"k={k}" for k in KS])]
    for ax, group, head, gname in ((axes[0], dep, "k-DEPENDENT — the quantity changes with k", "k-dependent"),
                                   (axes[1], ind, "k-INDEPENDENT — k only reduces estimator noise", "k-independent")):
        ends = []
        for c, (nm, f) in zip(C, group):
            xs, ys = [], []
            for k in KS:
                ser = f(k)
                if ser is None or any(ser[s].get(d) is None for s in SEEDS for d in doses):
                    continue
                r = rho(ser)
                if r is not None: xs.append(k); ys.append(r)
            if not xs: continue
            byk = dict(zip(xs, ys))
            csv.append((gname, nm, *[f"{byk[k]:.4f}" if k in byk else "" for k in KS]))
            ax.plot(xs, ys, color=c, marker="o", markersize=5.5, markeredgewidth=1.0,
                    markeredgecolor=SURF, zorder=3)
            ends.append([nm, xs[-1], ys[-1], c])
        # Nudge end labels apart: several series converge at k=64, and stacked text is
        # unreadable. pass@64 and grad_available@64 are bit-identical on all 20 doses of
        # all 3 seeds -- at k=64 no probe prompt is ever solved 64/64, so "solved at least
        # once" and "solved at least once AND missed at least once" are the same set. They
        # differ at smaller k (rho 0.50 vs 0.46 at k=8), so this is a property of the data,
        # not an aliased column.
        ends.sort(key=lambda e: e[2])
        # Gap measured against the SHARED y-axis, not this panel's own spread: the
        # k-independent series all land within ~0.01 of each other, so a spread-relative
        # gap is far too small to separate their labels.
        ylo, yhi = ax.get_ylim()
        gap = 0.045 * (yhi - ylo)
        for i in range(1, len(ends)):
            if ends[i][2] - ends[i - 1][2] < gap:
                ends[i][2] = ends[i - 1][2] + gap
        for nm, x, y, c in ends:
            ax.annotate(nm, (x, y), xytext=(7, 0), textcoords="offset points",
                        color=c, fontsize=8, va="center", weight="600")
        for nm, ls in (("train_loss", (0, (5, 3))), ("validation_loss", (0, (2, 2)))):
            if (LOSS or {}).get(nm):
                r = rho(LOSS[nm])
                if r is None: continue
                ax.axhline(r, color=INK2, lw=1.2, ls=ls, alpha=0.8, zorder=1)
                if ax is axes[0]:
                    ax.annotate(f"{nm}  (no generation)", (0, r), xytext=(2, 4),
                                textcoords="offset points", fontsize=7.5, color=INK2)
        # LINEAR x, not log: cost is linear in k, so the axis should be too. On a log
        # axis the step 32->64 looks like the step 1->2, while it actually costs 32 more
        # samples per prompt rather than 1. The bunching at the left is the real shape of
        # the trade-off -- almost all the cost sits in the last doubling.
        ax.set_xticks(KS)
        ax.set_xticklabels([str(k) if k in (1, 8, 16, 32, 64) else "" for k in KS], fontsize=8)
        ax.set_xlim(-2, 82); ax.grid(axis="y", zorder=0); ax.tick_params(length=0)
        ax.set_xlabel("k  =  samples per prompt  =  generation cost")
        ax.set_title(head, loc="left", fontsize=9.5, color=INK2)
    for nm in ("train_loss", "validation_loss"):
        if (LOSS or {}).get(nm):
            r = rho(LOSS[nm])
            if r is not None:
                csv.append(("no generation", nm, *[f"{r:.4f}"] * len(KS)))
    axes[0].set_ylabel("|Spearman| vs post-RL   (mean of 3 SFT seeds)")
    # Headroom so a nudged end label is not clipped by the top of the shared axis.
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + 0.09 * (hi - lo))
    fig.suptitle(f"Does more sampling buy more signal?  ({CORPUS['label']}){TARGET['note']}",
                 x=0.006, ha="left", fontsize=13, weight="700", color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = _out("rho_vs_k"); fig.savefig(p, dpi=170); plt.close(fig)
    p.with_suffix(".csv").write_text("\n".join(",".join(r) for r in csv) + "\n")
    return p


def fig5(pr, ps, per, fits, doses, P00, LOSS=None):
    """Four-signal bar comparison against post-RL.

    Correlations are over 21 doses: the 20 SFT checkpoints plus p00, the raw base model.

    validation_loss is the exception and is computed over the 20 SFT checkpoints alone,
    because the base model was never SFT-trained so the quantity does not exist for it.
    That is not a like-for-like comparison: p00 ranks last on the target AND last on every
    signal, so including it adds one guaranteed-correct pair and lifts every other bar by
    +0.054 to +0.088 (measured across all three targets). validation_loss is shown without
    that lift, so its bar understates it relative to its neighbours by roughly that much.
    Displaying the distinction was deliberately dropped from the figure; it is recorded
    here so the number is not misread later.

    The uncertainty slot is UMPIRE@16, the nominal top of its family. It beats UMPIRE@64
    under both targets, on both the 20-dose and the p00-inclusive metric:

        target        20 doses (16 / 64)     21 doses (16 / 64)
        all-3           0.513 / 0.480          0.580 / 0.551
        no_gsm8k        0.506 / 0.484          0.574 / 0.555

    Read that consistency with care on two counts. The gaps (+0.02 to +0.03) sit inside a
    seed-to-seed spread on either signal (each spans ~0.2 across the 3 SFT seeds), and the
    two targets are not independent evidence -- all-3 contains no_gsm8k. Separately, @16 subsamples the 64 draws into groups
    of 16 and so is draw-sensitive, whereas @64 uses every sample once and is the only
    estimator in the family with no subsampling variance at all.

    For scale, the whole family spans 0.44-0.48 on the 20-dose metric averaged over the
    three targets -- a 0.03 spread. predictive_entropy@4 (0.465) is the best entropy
    signal. Nothing here is separable; the k choice is presentational.

    terminated_frac is deliberately NOT used here: it measures how often generation ends
    in a stop token rather than a length cap, which is a truncation/formatting property,
    not uncertainty -- despite scoring higher (0.508) than anything in this family.
    """
    _pt = p00_target()
    if _pt is None:
        print(f"  skip {_out('x').name}: arm has no base-model RL run (no p00 target)")
        return None
    p00_rl, p00_sft = _pt
    col = lambda c: {s: {d: per[s][d][c] for d in doses} for s in SEEDS}

    ukey = "full_with_prompt@16"
    unc = ({s: fits[s][ukey]["umpire_pooled"] for s in SEEDS}
           if all(ukey in fits[s] for s in SEEDS) else None)
    unc_p00 = fits["seed1"][ukey]["umpire_pooled"].get("p00") if unc else None
    # Colours reuse the family hues from FAM so a metric keeps its colour across every
    # figure in the set: pass@k green, UMPIRE orange, SFT losses purple. Validated
    # all-pairs for CVD (worst dE 9.2); the green sits at 2.74:1 on this surface, which
    # is legal only because every bar carries a visible name and value label.
    rows = [("SFT benchmark\nperformance", {s: ps[s] for s in SEEDS}, p00_sft, "#2a78d6"),
            ("Validation loss", (LOSS or {}).get("validation_loss"), None, "#4a3aa7"),
            ("Pass@k", col("pass@64"), (P00 or {}).get("pass@64"), "#1baf7a"),
            # SFT-data version carries the bare category name; the RL-data version keeps
            # the metric named. Which metric it is either way is UMPIRE@16 (see below and
            # the findings log), so dropping it from the label loses nothing recoverable.
            ("Uncertainty" if CORPUS["tag"] == "sftdata" else "Uncertainty\n(UMPIRE@k)",
             unc, unc_p00, "#eb6834")]

    out = []
    for nm, ser, pv, c in rows:
        if not ser: continue
        x = lambda s: [ser[s][d] for d in doses]
        y = lambda s: [pr[s][d] for d in doses]
        a = ([spearman([pv] + x(s), [p00_rl] + y(s)) for s in SEEDS] if pv is not None
             else [spearman(x(s), y(s)) for s in SEEDS])
        out.append((nm, [abs(v) for v in a], c))

    # Pure white here, not the off-white SURF the rest of the set uses: this one is meant
    # to drop into a slide/paper where the surrounding page is #ffffff.
    # Real Arial, installed per-user in ~/.fonts from the Microsoft corefonts cab
    # (downloads.sourceforge.net/corefonts/arial32.exe, extracted with cabextract) -- the
    # redistributable package, no root and nothing touched system-wide on this shared box.
    # The clones after it are metric-compatible fallbacks for machines without it.
    # Axis text is pure black, not the INK2 grey the rest of the set uses.
    FONT = ["Arial", "Liberation Sans", "Arimo", "Helvetica", "Nimbus Sans", "DejaVu Sans"]
    BLACK = "#000000"
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    for i, (nm, v, c) in enumerate(out):
        m = st.mean(v)
        ax.bar(i, m, 0.56, color=c, zorder=3)
        ax.annotate(f"{m:.3f}", (i, m), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=13, color=BLACK, weight="600", family=FONT)
    ax.set_xticks(range(len(out)))
    ax.set_xticklabels([r[0] for r in out], fontsize=13, weight="600",
                       color=BLACK, family=FONT)
    ax.tick_params(axis="y", labelsize=13, colors=BLACK)
    for t in ax.get_yticklabels():
        t.set_weight("600"); t.set_color(BLACK); t.set_family(FONT)
    ax.set_ylabel("Spearman's rank correlation", fontsize=13, weight="600",
                  color=BLACK, family=FONT)
    ax.set_ylim(0, max(st.mean(r[1]) for r in out) * 1.14)
    ax.grid(axis="y", zorder=0); ax.tick_params(length=0)
    fig.tight_layout()
    p = _out("four_signals_p00")
    fig.savefig(p, dpi=170, facecolor="white"); plt.close(fig)
    return p


CORPORA = ({"sub": "gen", "tag": "rldata", "label": "RL-data prompts"},
           {"sub": "gen_sft", "tag": "sftdata", "label": "SFT-data prompts"})
# Two variants only: the target with GSM8K in it, and without. GSM8K test shares its
# distribution with the SFT train/val splits, so the pair is what isolates distributional
# overlap from genuine RL prediction. (A GSM8K-alone variant was tried and dropped -- a
# single 300-problem benchmark carries ~2x the eval stderr of the 3-benchmark mean, so it
# buys a noisier target for a contrast this pair already makes.)
VARIANTS = ({"exclude": (), "dir": "", "note": ""},
            {"exclude": ("grade_gsm8k",), "dir": "no_gsm8k",
             "note": "   [target: SVAMP+MultiArith]"})


def main():
    for variant in VARIANTS:
        TARGET.update(variant)
        print(f"\n########## target dir: {variant['dir'] or 'results_updated/'} ##########")
        _one_pass()


def _one_pass():
    for corpus in CORPORA:
        CORPUS.update(corpus)
        if not (G / corpus["sub"]).exists():
            print(f"skip {corpus['tag']}: no {corpus['sub']}/"); continue
        pr, ps, per, fits, doses, P00, LOSS = load()
        print(f"--- {corpus['tag']}: {len(doses)} doses ---")
        print("wrote", fig1(pr, ps, per, fits, doses, P00, with_p00=False, LOSS=LOSS))
        print("wrote", fig1(pr, ps, per, fits, doses, P00, with_p00=True, LOSS=LOSS))
        print("wrote", fig2(pr, ps, per, fits, doses, LOSS))
        print("wrote", fig3(pr, ps, per, fits, doses, LOSS))
        print("wrote", fig2_p00(pr, ps, per, fits, doses, P00, LOSS))
        print("wrote", fig2_plateau(pr, ps, per, fits, doses, LOSS))
        print("wrote", fig4(pr, ps, per, fits, doses, LOSS))
        print("wrote", fig5(pr, ps, per, fits, doses, P00, LOSS))


if __name__ == "__main__":
    main()
