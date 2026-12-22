# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Eval accuracy against SFT step for the finished-only 20k SFT runs (1, 2, 4, 6 and 8 epochs; 156 steps
per epoch), one line per run: the mean over the six benchmarks and over the four math ones (AIME24,
AIME25, AMC23, MATH500). Reads eval_results*/Qwen3-4B-Base-sft20kfin_ep<E>-step<N> as
scripts/plot_eval_vs_rl_steps.py does; checkpoints missing a benchmark are left out.

    uv run scripts/plot_sft20kfin_runs.py [--epochs 1 2 4 6 8] [--out x.png]

Default out: eval_analysis/grpo_deepmath_dapo_20k/Qwen3-4B-Base-sft20kfin_eval_vs_steps_all_runs.png
"""

import argparse
import glob
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_eval_vs_rl_steps import BENCHMARKS, MATH4, RESULT_DIRS, ROOT, load_scores  # noqa: E402

MODEL = "Qwen3-4B-Base"
STEPS_PER_EPOCH = 156


def run_scores(epochs):
    """SFT step -> scores for the complete checkpoints of the <epochs>-epoch run."""
    prefix = f"{MODEL}-sft20kfin_ep{epochs}-step"
    names = {Path(x).name for d in RESULT_DIRS for x in glob.glob(str(d / f"{prefix}*"))}
    out = {}
    for name in names:
        if (m := re.fullmatch(rf"{re.escape(prefix)}(\d+)", name)) and (s := load_scores(name)) and len(s) == len(BENCHMARKS):
            out[int(m.group(1))] = s
    return dict(sorted(out.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    p.add_argument("--out", type=Path, default=ROOT / "eval_analysis/grpo_deepmath_dapo_20k" / f"{MODEL}-sft20kfin_eval_vs_steps_all_runs.png")
    args = p.parse_args()

    runs = {e: run_scores(e) for e in args.epochs}
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True)
    fig.suptitle(f"{MODEL}, finished-only 20k SFT: eval accuracy vs SFT step, one line per run length ({STEPS_PER_EPOCH} steps per epoch)", fontsize=12)
    panels = [("Mean of 6 benchmarks", list(BENCHMARKS)), ("Mean of 4 math benchmarks (AIME24, AIME25, AMC23, MATH500)", MATH4)]
    max_step = max((s for r in runs.values() for s in r), default=STEPS_PER_EPOCH)
    for ax, (title, names) in zip(axes, panels):
        for i, (e, r) in enumerate(runs.items()):
            if not r:
                continue
            xs = list(r)
            ys = [100 * sum(r[s][n] for n in names) / len(names) for s in xs]
            color = cmap(i / max(1, len(runs) - 1) * 0.9)
            ax.plot(xs, ys, "o-", color=color, lw=2, ms=5, label=f"{e} epoch{'s' if e > 1 else ''} ({ys[-1]:.1f} at step {xs[-1]})")
            ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0), va="center", fontsize=8, color=color)
        for k in range(1, max_step // STEPS_PER_EPOCH + 1):  # epoch boundaries
            ax.axvline(k * STEPS_PER_EPOCH, color="gray", lw=0.6, ls=":", alpha=0.6)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"SFT training step (dotted lines: every {STEPS_PER_EPOCH} steps = 1 epoch)")
        ax.set_ylabel("accuracy (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right", title="SFT run length", title_fontsize=8)
        ax.set_xticks([k * STEPS_PER_EPOCH for k in range(0, max_step // STEPS_PER_EPOCH + 1)])
        ax.set_xlim(0, max_step * 1.06)  # room for the end labels
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")
    for e, r in runs.items():
        print(f"  {e} epochs: " + "  ".join(f"{s}: {100 * sum(v.values()) / len(v):.1f}/{100 * sum(v[n] for n in MATH4) / 4:.1f}" for s, v in r.items()))


if __name__ == "__main__":
    main()
