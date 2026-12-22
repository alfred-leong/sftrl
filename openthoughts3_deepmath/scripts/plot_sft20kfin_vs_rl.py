# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
SFT vs RL for the finished-only 20k SFT runs: eval accuracy of each run's final checkpoint (1, 2, 4, 6, 8 epochs;
156 steps per epoch) against its length, and for each final checkpoint a grpo_deepmath_dapo run started from, that
run's accuracy after --rl-step RL steps drawn straight above (or below) it, joined by an arrow labelled with the change.
Same layout as scripts/plot_sft_vs_rl.py: the mean over the six benchmarks and over the four math ones, then each benchmark.

    uv run scripts/plot_sft20kfin_vs_rl.py [--rl-step 100] [--epochs 1 2 4 6 8] [--out x.png]

Reads Qwen3-4B-Base-sft20kfin_ep<E>-step<156 E> and ...-grpo_deepmath_dapo-step<rl-step> from eval_results*/;
RL points appear as their evals land. Default out:
eval_analysis/grpo_deepmath_dapo_20k/Qwen3-4B-Base-sft20kfin_sft_vs_grpo_deepmath_dapo-step<rl-step>.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_eval_vs_rl_steps import BENCHMARKS, ROOT, load_scores  # noqa: E402
from plot_sft_vs_rl import MIN_ARROW_BENCH, arrow, means  # noqa: E402

MODEL = "Qwen3-4B-Base"
STAGE = "grpo_deepmath_dapo"
STEPS_PER_EPOCH = 156


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rl-step", type=int, default=100)
    p.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or ROOT / "eval_analysis/grpo_deepmath_dapo_20k" / f"{MODEL}-sft20kfin_sft_vs_{STAGE}-step{args.rl_step}.png"

    sft, rl = {}, {}
    for e in args.epochs:
        s = e * STEPS_PER_EPOCH
        name = f"{MODEL}-sft20kfin_ep{e}-step{s}"
        if (v := load_scores(name)) and len(v) == len(BENCHMARKS):
            sft[e] = v
        if (v := load_scores(f"{name}-{STAGE}-step{args.rl_step}")) and len(v) == len(BENCHMARKS):
            rl[e] = v
    rl = {e: v for e, v in rl.items() if e in sft}
    rl_label = f"{args.rl_step} GRPO steps"
    xs = list(sft)

    fig, axes = plt.subplots(2, 1, figsize=(10, 10.5), sharex=True)
    fig.suptitle(f"{MODEL}, finished-only 20k SFT: each run's final checkpoint, and after {rl_label} from it", fontsize=11.5)

    ax = axes[0]
    for idx, (label, color, mk) in enumerate([("mean of 6 benchmarks", "C3", "o"), ("mean of 4 math benchmarks", "C0", "s")]):
        ys = [means(sft[e])[idx] for e in xs]
        ax.plot(xs, ys, f"{mk}-", color=color, lw=2, label=f"SFT, {label}")
        for x, y in zip(xs, ys):
            below = x in rl and means(rl[x])[idx] < y
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7 if below else -13), ha="center", fontsize=8, color=color)
        for i, (e, r) in enumerate(rl.items()):
            y0, y1 = means(sft[e])[idx], means(r)[idx]
            ax.plot([e], [y1], "o", color=color, ms=9, mfc="white", mew=2, label=f"after {rl_label}, {label}" if i == 0 else None)
            ax.annotate(f"{y1:.1f} ({round(y1 - y0, 1) + 0:+.1f})", (e, y1), textcoords="offset points", xytext=(8, 0), va="center", fontsize=8,
                        color=color, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9), zorder=5)
            arrow(ax, e, y0, y1, color)
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Mean eval accuracy (filled: SFT final checkpoint; hollow: after RL from it)", fontsize=10.5)
    ax.grid(alpha=0.3)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    for i, name in enumerate(BENCHMARKS):
        color = f"C{i}"
        ax.plot(xs, [100 * sft[e][name] for e in xs], "o-", color=color, ms=4, label=name)
        for e, r in rl.items():
            y0, y1 = 100 * sft[e][name], 100 * r[name]
            ax.plot([e], [y1], "o", color=color, ms=7, mfc="white", mew=1.5)
            arrow(ax, e, y0, y1, color, MIN_ARROW_BENCH)
    ax.plot([], [], "o", color="gray", mfc="white", mew=1.5, label=f"after {rl_label}")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Per-benchmark accuracy", fontsize=10.5)
    ax.legend(fontsize=8, ncol=4, loc="center", bbox_to_anchor=(0.5, 0.6))  # the empty band between ~50% and ~80%
    ax.grid(alpha=0.3)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{e} epoch{'s' if e > 1 else ''}\n(step {e * STEPS_PER_EPOCH})" for e in xs])
    ax.set_xlabel("SFT run length (its final checkpoint)")
    ax.set_xlim(min(xs) - 0.5, max(xs) + 0.8)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    for e in xs:
        six, m4 = means(sft[e])
        line = f"  SFT {e} ep (step {e * STEPS_PER_EPOCH:4d}): mean {six:5.1f}  math4 {m4:5.1f}"
        if e in rl:
            rsix, rm4 = means(rl[e])
            line += f"   -> RL: mean {rsix:5.1f} ({rsix - six:+.1f})  math4 {rm4:5.1f} ({rm4 - m4:+.1f})"
        print(line)


if __name__ == "__main__":
    main()
