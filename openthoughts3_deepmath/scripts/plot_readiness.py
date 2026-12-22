# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8", "pandas", "numpy"]
# ///
"""
Figures for the GRPO-readiness probe (scripts/readiness_probe.py): reads probes/readiness/
(metrics.csv, labels.json) and the grpo_deepmath_dapo runs' training logs, writes PNGs to
eval_analysis/readiness/.

    uv run scripts/plot_readiness.py [--probe probes/readiness] [--model Qwen3-4B-Base]

  1_gain_vs_sft_step.png      GRPO gain (math4, step 100 and mean of 50-100) per SFT start, with
                              the SFT start's eval rerun spread as the noise scale
  2_metrics_vs_sft_step.png   the main probe metrics over the 8 SFT checkpoints (95% bootstrap over
                              prompts), checkpoints with a GRPO run marked
  3_redundancy_with_step.png  |Spearman| of every metric with SFT step (8 checkpoints) and Spearman
                              with GRPO gain (labelled checkpoints) against SFT step's own
  4_metrics_vs_gain.png       candidate metrics against GRPO gain for the labelled checkpoints
  5_probe_vs_grpo_log.png     probe's DAPO-filtered share (32 prompts) against the GRPO run's own
                              logged share over its first 3 steps (~1,000 prompts)
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from readiness_labels import math4  # noqa: E402

# Reference palette (dataviz skill), light mode; first three slots validate all-pairs.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
FAMILY = {"T": (BLUE, "GRPO data"), "E": (ORANGE, "eval data"), "C": (AQUA, "combined")}
NAMES = {
    "T_pass1": "pass@1",
    "T_pass16": "pass@16",
    "T_headroom": "headroom pass@16 - pass@1",
    "T_learn8": "learnable share (8 rollouts)",
    "T_learn16": "learnable share (16 rollouts)",
    "T_signal": "mean p(1-p)",
    "T_all_wrong": "all-wrong share",
    "T_all_right": "all-right share",
    "T_trunc": "truncation rate",
    "E_pass1": "pass@1",
    "E_pass16": "pass@16",
    "E_headroom": "headroom pass@16 - pass@1",
    "E_learn8": "learnable share (8 rollouts)",
    "E_learn16": "learnable share (16 rollouts)",
    "E_signal": "mean p(1-p)",
    "E_all_wrong": "all-wrong share",
    "E_all_right": "all-right share",
    "E_trunc": "truncation rate",
    "C_signal_x_headroom": "signal(T) x headroom(E)",
    "C_trunc_adj_signal_x_headroom": "signal(T) x (1 - trunc(T)) x headroom(E)",
    "C_joint_learn": "joint learnable share",
    "C_difficulty_gap": "difficulty gap T vs E",
    "C_explore": "uncertainty on wrong(E) x learnable(T)",
}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.labelcolor": INK2,
        "font.size": 9,
        "text.color": INK,
    }
)


def label(k):
    fam = FAMILY[k[0]][1]
    return f"{NAMES.get(k, k[2:])}\n({fam})"


def grpo_log_share(model, step):
    """Mean DAPO same-score share over GRPO steps 1-3 from the run's metrics files, or None."""
    vals = []
    for f in sorted((ROOT / "checkpoints/grpo_deepmath_dapo" / model / str(step)).glob("metrics_*.jsonl")):
        for line in open(f):
            d = json.loads(line)
            s, x = d.get("step"), d.get("data", d)
            if s is not None and 1 <= s <= 3 and "training/filter_groups/same_score_share" in x:
                vals.append(x["training/filter_groups/same_score_share"])
    return float(np.mean(vals)) if vals else None


def fig_gain(lab, model, out):
    starts = sorted(lab["gain_step100"], key=lambda s: int(s[3:]))
    steps = [int(s[3:]) for s in starts]
    spread = []
    for s in starts:
        runs = math4(f"{model}-sft-step{s[3:]}") + math4(f"{model}-sft-step{s[3:]}-local")
        spread.append((max(runs) - min(runs)) / 2 if len(runs) > 1 else np.nan)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axhline(0, color=INK2, lw=0.8)
    g100 = [lab["gain_step100"][s] for s in starts]
    gm = [lab["gain_mean50_100"].get(s, np.nan) for s in starts]
    ax.errorbar(steps, g100, yerr=np.nan_to_num(spread), fmt="o-", color=BLUE, lw=2, ms=8, capsize=4, mec=SURFACE, mew=2, label="GRPO step 100 - SFT")
    ax.plot(steps, gm, "s--", color=ORANGE, lw=2, ms=7, mec=SURFACE, mew=2, label="mean of GRPO steps 50-100 - SFT")
    for x, y in zip(steps, g100):
        ax.annotate(f"{y:+.1f}", (x, y), xytext=(8, 4), textcoords="offset points", color=INK, fontsize=8)
    ax.set_xticks(steps)
    ax.set_xlabel("SFT step of the GRPO start (2 epochs = 6250)")
    ax.set_ylabel("GRPO gain, math4 points")
    ax.set_title(f"{model}: GRPO gain falls with SFT step", loc="left")
    ax.text(0, -0.3, "math4 = mean of AIME24, AIME25, AMC23, MATH500 (evalchemy). grpo_deepmath_dapo, 100 steps.\nError bars: half the range between the SFT start's eval reruns (the label's noise scale).", transform=ax.transAxes, fontsize=7, color=INK2, va="top")
    ax.legend(loc="upper right")
    fig.savefig(out / "1_gain_vs_sft_step.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_metrics_vs_step(m, lab, out):
    keys = ["T_learn8", "T_signal", "T_trunc", "E_pass1", "E_headroom", "C_signal_x_headroom"]
    d = m[m["sft_step"] > 0]
    labelled = {int(s[3:]) for s in lab["gain_step100"]}
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for ax, k in zip(axes.flat, keys):
        c = FAMILY[k[0]][0]
        x = d["sft_step"].to_numpy()
        ax.fill_between(x, d[f"{k}_lo"], d[f"{k}_hi"], color=c, alpha=0.15, lw=0)
        ax.plot(x, d[k], "-", color=c, lw=2)
        for xi, yi in zip(x, d[k]):
            ax.plot(xi, yi, "o", color=c if xi in labelled else SURFACE, mec=c, mew=2, ms=8)
        ax.set_title(label(k), loc="left", fontsize=9.5)
        ax.set_xticks(x)
        ax.tick_params(axis="x", rotation=45)
    for ax in axes[1]:
        ax.set_xlabel("SFT step")
    fig.suptitle("Probe metrics move with SFT step: 32 prompts x 16 rollouts per set, 95% bootstrap over prompts", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, -0.02, "Filled markers: checkpoints with a GRPO run (gain known). Blue = GRPO training data, orange = eval data, aqua = combined.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "2_metrics_vs_sft_step.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def rank(x):
    return pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()


def spearman(x, y):
    a, b = rank(x), rank(y)
    return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan


def fig_redundancy(m, lab, out):
    d = m[m["sft_step"] > 0]
    keys = [k for k in d.columns if k[:2] in ("T_", "E_", "C_") and not k.endswith(("_lo", "_hi")) and "nll" not in k and k not in ("T_len", "E_len")]
    gl = lab["gain_step100"]
    dl = d.loc[[s for s in gl if s in d.index]]
    gain = np.array([gl[s] for s in dl.index])
    rs = {k: spearman(d[k], d["sft_step"]) for k in keys}
    rg = {k: spearman(dl[k], gain) for k in keys}
    step_rg = spearman(dl["sft_step"], gain)
    order = sorted(keys, key=lambda k: abs(rs[k]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 0.28 * len(order) + 1.6), sharey=True)
    y = np.arange(len(order))
    cols = [FAMILY[k[0]][0] for k in order]
    a1.barh(y, [abs(rs[k]) for k in order], color=cols, height=0.65)
    a1.set_yticks(y)
    a1.set_yticklabels([f"{NAMES.get(k, k[2:])} [{k[0]}]" for k in order], fontsize=7.5)
    a1.set_xlim(0, 1)
    a1.set_xlabel("|Spearman| with SFT step (8 SFT checkpoints)")
    a1.set_title("How much is just SFT step?", loc="left")
    a2.axvline(abs(step_rg), color=INK, lw=1.2, ls="--")
    a2.text(abs(step_rg), len(order) - 0.3, f" SFT step itself: |rho| = {abs(step_rg):.1f}", fontsize=7.5, color=INK, va="bottom")
    a2.scatter([abs(rg[k]) for k in order], y, c=cols, s=60, edgecolors=SURFACE, linewidths=2, zorder=3)
    a2.set_xlim(0, 1.05)
    a2.set_xlabel(f"|Spearman| with GRPO gain ({len(dl)} labelled starts)")
    a2.set_title("Does it predict GRPO gain better than step?", loc="left")
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, ms=8, label=n) for c, n in FAMILY.values()]
    a1.legend(handles=handles, loc="lower right", title="[T] [E] [C]", title_fontsize=7)
    fig.text(0.01, -0.01, f"With only {len(dl)} labels rho is coarse (a handful of possible values): to beat step a metric must also order the 3125/6250 pair, whose gain gap (1.6) is within eval rerun noise.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "3_redundancy_with_step.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_metrics_vs_gain(m, lab, out):
    keys = ["T_learn8", "T_signal", "E_headroom", "C_signal_x_headroom", "C_joint_learn", "E_all_right"]
    gl = lab["gain_step100"]
    d = m.loc[[s for s in sorted(gl, key=lambda s: int(s[3:])) if s in m.index]]
    gain = np.array([gl[s] for s in d.index])
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), sharey=True)
    for ax, k in zip(axes.flat, keys):
        c = FAMILY[k[0]][0]
        x = d[k].to_numpy()
        ax.errorbar(x, gain, xerr=[x - d[f"{k}_lo"], d[f"{k}_hi"] - x], fmt="o", color=c, ms=8, mec=SURFACE, mew=2, capsize=3, lw=1.2)
        for xi, yi, s in zip(x, gain, d.index):
            ax.annotate(s[3:], (xi, yi), xytext=(6, 5), textcoords="offset points", fontsize=7.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"{label(k)}   rho = {spearman(x, gain):+.1f}", loc="left", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("GRPO gain (math4, step 100)")
    fig.suptitle("Candidate metrics against GRPO gain (points labelled by SFT step; x error bars = 95% bootstrap over prompts)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, -0.02, f"SFT step alone: rho = {spearman(d['sft_step'], gain):+.1f}. Every interval spans the 3125/6250 ordering, so no metric separates them reliably.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "4_metrics_vs_gain.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_probe_vs_log(m, model, out):
    rows = []
    for s in m.index:
        if not s.startswith("sft"):
            continue
        log = grpo_log_share(model, int(s[3:]))
        if log is not None:
            r = m.loc[s]
            rows.append((int(s[3:]), 1 - r["T_learn8"], 1 - r["T_learn8_hi"], 1 - r["T_learn8_lo"], log))
    if not rows:
        return
    rows.sort()
    st, p, lo, hi, lg = map(np.array, zip(*rows))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = np.arange(len(st))
    ax.errorbar(xs - 0.08, p, yerr=[p - lo, hi - p], fmt="o", color=BLUE, ms=8, mec=SURFACE, mew=2, capsize=4, lw=1.5, label="probe: 32 prompts x first 8 rollouts")
    ax.plot(xs + 0.08, lg, "D", color=ORANGE, ms=8, mec=SURFACE, mew=2, label="GRPO run's own log, steps 1-3 (~1,000 prompts)")
    for x, a, b in zip(xs, p, lg):
        ax.annotate(f"{a:.2f}", (x - 0.08, a), xytext=(-30, 0), textcoords="offset points", fontsize=7.5, color=INK2, va="center")
        ax.annotate(f"{b:.2f}", (x + 0.08, b), xytext=(8, 0), textcoords="offset points", fontsize=7.5, color=INK2, va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"SFT {s}" for s in st])
    ax.set_xlim(-0.6, len(st) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of prompts DAPO filters\n(all 8 rollouts right or all wrong)")
    ax.set_title("32 prompts is too few: the probe misses GRPO's own estimate", loc="left")
    ax.legend(loc="upper left")
    fig.savefig(out / "5_probe_vs_grpo_log.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe", default=str(ROOT / "probes/readiness"))
    p.add_argument("--model", default="Qwen3-4B-Base")
    p.add_argument("--out", default=str(ROOT / "eval_analysis/readiness"))
    args = p.parse_args()
    probe, out = Path(args.probe), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(probe / "metrics.csv", index_col=0)
    lab = json.load(open(probe / "labels.json"))
    fig_gain(lab, args.model, out)
    fig_metrics_vs_step(m, lab, out)
    fig_redundancy(m, lab, out)
    fig_metrics_vs_gain(m, lab, out)
    fig_probe_vs_log(m, args.model, out)
    print("wrote", *sorted(f.name for f in out.glob("*.png")))


if __name__ == "__main__":
    main()
