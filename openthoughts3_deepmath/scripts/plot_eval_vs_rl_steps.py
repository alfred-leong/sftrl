# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Plot an RL run's (GRPO / OPD / DeepMath GRPO) checkpoint eval scores against its training step,
with the model it started from as step 0.

    uv run scripts/plot_eval_vs_rl_steps.py Qwen3-4B-Base base --stage grpo_deepmath
    uv run scripts/plot_eval_vs_rl_steps.py Qwen3-4B-Base 1563 --stage grpo        # start = SFT step 1563
    uv run scripts/plot_eval_vs_rl_steps.py Qwen3-4B-Base 1563 --stage opd --out /tmp/x.png

Reads eval.sh results (eval_results/ and eval_results_summary/, several results files per
checkpoint merged newest last, as scripts/plot_eval_vs_steps.py does):
  <model>-<init>-<stage>-step<N>   for init=base: <model>-base-<stage>-step<N>, step 0 = <model>
                                    for init=<sft_step>: <model>-sft<sft_step>-<stage>-step<N>,
                                    step 0 = <model>-sft-step<sft_step>
and writes eval_analysis/<stage>/<model>-<init>-<stage>_eval_vs_steps.png with two panels sharing the
step axis: the mean accuracy over the six benchmarks (checkpoints with all six only) and each
benchmark's accuracy. The top panel also plots the mean over the four math benchmarks (AIME24, AIME25,
AMC23, MATH500) for checkpoints that have those. The step 0 point is drawn hollow.
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIRS = [ROOT / "eval_results", ROOT / "eval_results_summary"]
BENCHMARKS = {  # name -> (results key, accuracy field)
    "AIME24": ("AIME24", "accuracy_avg"),
    "AIME25": ("AIME25", "accuracy_avg"),
    "AMC23": ("AMC23", "accuracy_avg"),
    "MATH500": ("MATH500", "accuracy"),
    "GPQADiamond": ("GPQADiamond", "accuracy_avg"),
    "LiveCodeBenchv5": ("LiveCodeBenchv5", "accuracy_avg"),
}
MATH4 = ["AIME24", "AIME25", "AMC23", "MATH500"]


def load_scores(name: str):
    """Merged results of eval_results*/<name> and <name>-rerun (re-evals, which override the benchmarks they
    cover), newest results file last; None if there are none."""
    files = []
    for d in RESULT_DIRS:
        for n in (name, f"{name}-rerun"):
            files += glob.glob(str(d / n / "**" / "results_*.json"), recursive=True)
    if not files:
        return None
    res = {}
    for f in sorted(files, key=lambda f: Path(f).name):
        res.update(json.load(open(f))["results"])
    return {n: res[k][field] for n, (k, field) in BENCHMARKS.items() if k in res}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("init", help="base, or the SFT step the run started from")
    p.add_argument("--stage", default="grpo", help="grpo, opd, grpo_deepmath or grpo_deepmath_dapo")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    init_tag = "base" if args.init == "base" else f"sft{args.init}"
    run = f"{args.model}-{init_tag}-{args.stage}"
    start_name = args.model if args.init == "base" else f"{args.model}-sft-step{args.init}"
    out = args.out or ROOT / "eval_analysis" / args.stage / f"{run}_eval_vs_steps.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    evals = {}
    start = load_scores(start_name)
    if start:
        evals[0] = start
    names = set()
    for d in RESULT_DIRS:
        names.update(Path(x).name for x in glob.glob(str(d / f"{run}-step*")))
    for name in names:
        if not (m := re.search(r"-step(\d+)$", name)):
            continue  # e.g. <run>-step<N>-rerun, merged into <run>-step<N> by load_scores
        step = int(m.group(1))
        s = load_scores(name)
        if s:
            evals[step] = s
    if not evals:
        sys.exit(f"no results for {run}-step* or {start_name}")
    evals = dict(sorted(evals.items()))
    steps = list(evals)
    means = {s: 100 * sum(v.values()) / len(v) for s, v in evals.items() if len(v) == len(BENCHMARKS)}
    math_means = {s: 100 * sum(v[n] for n in MATH4) / len(MATH4) for s, v in evals.items() if all(n in v for n in MATH4)}
    start_label = f"untrained {args.model}" if args.init == "base" else f"SFT step {args.init}"

    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    fig.suptitle(f"{args.model}, {args.stage} from {start_label}: eval accuracy vs RL step", fontsize=13)

    ax = axes[0]
    if means:
        ax.plot(list(means), list(means.values()), "o-", color="C3", lw=2, label="mean of 6 benchmarks")
    for s, m in means.items():
        ax.annotate(f"{m:.1f}", (s, m), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)  # below: the math4 line above it is usually higher
    if 0 in means:
        ax.plot([0], [means[0]], "o", mfc="white", color="C3", label=f"step 0 = {start_label}")
    ax.plot(list(math_means), list(math_means.values()), "s-", color="C0", lw=2, label="mean of 4 math benchmarks")
    for s, m in math_means.items():
        ax.annotate(f"{m:.1f}", (s, m), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    if 0 in math_means:
        ax.plot([0], [math_means[0]], "s", mfc="white", color="C0")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Mean eval accuracy", fontsize=11)
    lo, hi = ax.get_ylim()  # show at least a 6-point range so eval noise (~±2) does not look like a trend
    if hi - lo < 6:
        ax.set_ylim((lo + hi) / 2 - 3, (lo + hi) / 2 + 3)
        lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.03 * (hi - lo))  # room for the labels under the lowest point and over the highest
    ax.legend(fontsize=9, loc="center right")  # the gap between the two mean lines
    ax.grid(alpha=0.3)

    ax = axes[1]
    for i, name in enumerate(BENCHMARKS):
        xs = [s for s in steps if name in evals[s]]
        if not xs:
            continue
        ax.plot(xs, [100 * evals[s][name] for s in xs], "o-", color=f"C{i}", label=f"{name} ({100 * evals[xs[-1]][name]:.1f} at {xs[-1]})")
        if xs[0] == 0:
            ax.plot([0], [100 * evals[0][name]], "o", mfc="white", color=f"C{i}")
    ax.set_ylabel("accuracy (%)")
    ax.set_xlabel(f"{args.stage} training step" + ("  (hollow marker at step 0: the start model)" if 0 in evals else ""))
    ax.set_title("Per-benchmark accuracy", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    axes[0].set_xlim(left=-max(steps) * 0.02)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    for s in steps:
        mean = f"{means[s]:5.1f}" if s in means else "  n/a"
        math = f"{math_means[s]:5.1f}" if s in math_means else "  n/a"
        print(f"  step {s:>4}: mean {mean}  math4 {math}  " + "  ".join(f"{n} {100 * v:5.1f}" for n, v in evals[s].items()))


if __name__ == "__main__":
    main()
