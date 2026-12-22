# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
pass@k version of scripts/plot_sft20kfin_vs_rl.py: pass@k of each finished-only 20k SFT run's final checkpoint
(1, 2, 4, 6, 8 epochs; 156 steps per epoch) against its length, and for each final checkpoint a grpo_deepmath_dapo
run started from, that run's pass@k after --rl-step RL steps drawn above (or below) it with the change.

k is every sample the eval draws per question: 10 for AIME24, AIME25, AMC23; 3 for GPQADiamond; 1 for MATH500
(pass@1 = accuracy). LiveCodeBenchv5 is left out: the SFT results kept only its last repeat, so no pass@k for them.
Two panels: the mean pass@k over the 5 benchmarks and over the 4 math ones, then each benchmark.

    uv run scripts/plot_sft20kfin_vs_rl_passk.py [--rl-step 100] [--epochs 1 2 4 6 8] [--out x.png]

Needs per_question_correct (scripts/backfill_per_question_correct.py for older results). Default out:
eval_analysis/grpo_deepmath_dapo_20k/Qwen3-4B-Base-sft20kfin_sft_vs_grpo_deepmath_dapo-step<rl-step>_passk.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_eval_vs_rl_steps import BENCHMARKS, ROOT  # noqa: E402
from plot_sft_vs_rl import MIN_ARROW_BENCH, arrow  # noqa: E402
from plot_sft_vs_rl_passk import load_passk  # noqa: E402

MODEL = "Qwen3-4B-Base"
STAGE = "grpo_deepmath_dapo"
STEPS_PER_EPOCH = 156
BENCHES = [b for b in BENCHMARKS if b != "LiveCodeBenchv5"]
MATH = ["AIME24", "AIME25", "AMC23", "MATH500"]


def pk_means(v):
    """(mean pass@k over BENCHES, over MATH), in %."""
    return tuple(100 * sum(v[b][0] for b in bs) / len(bs) for bs in (BENCHES, MATH))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rl-step", type=int, default=100)
    p.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or ROOT / "eval_analysis/grpo_deepmath_dapo_20k" / f"{MODEL}-sft20kfin_sft_vs_{STAGE}-step{args.rl_step}_passk.png"

    sft, rl = {}, {}
    for e in args.epochs:
        name = f"{MODEL}-sft20kfin_ep{e}-step{e * STEPS_PER_EPOCH}"
        if all(b in (v := load_passk(name)) for b in BENCHES):
            sft[e] = v
        if e in sft and all(b in (v := load_passk(f"{name}-{STAGE}-step{args.rl_step}")) for b in BENCHES):
            rl[e] = v
    ks = {b: x[1] for v in [*sft.values(), *rl.values()] for b, x in v.items()}
    rl_label = f"{args.rl_step} GRPO steps"
    xs = list(sft)

    fig, axes = plt.subplots(2, 1, figsize=(10, 10.5), sharex=True)
    fig.suptitle(f"{MODEL}, finished-only 20k SFT: pass@k of each run's final checkpoint, and after {rl_label} from it",
                 fontsize=11.5)

    ax = axes[0]
    for idx, (label, color, mk) in enumerate([("mean of 5 benchmarks (no LCB)", "C3", "o"), ("mean of 4 math benchmarks", "C0", "s")]):
        ys = [pk_means(sft[e])[idx] for e in xs]
        ax.plot(xs, ys, f"{mk}-", color=color, lw=2, label=f"SFT, {label}")
        for x, y in zip(xs, ys):
            below = x in rl and pk_means(rl[x])[idx] < y
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(-8, 0) if below else (0, -13),
                        ha="right" if below else "center", va="center" if below else "baseline", fontsize=8, color=color)
        for i, (e, r) in enumerate(rl.items()):
            y0, y1 = pk_means(sft[e])[idx], pk_means(r)[idx]
            ax.plot([e], [y1], "o", color=color, ms=9, mfc="white", mew=2, label=f"after {rl_label}, {label}" if i == 0 else None)
            close = abs(pk_means(r)[0] - pk_means(r)[1]) < 1.5  # the two RL labels would collide: split them
            dy = (6 if pk_means(r)[idx] >= pk_means(r)[1 - idx] else -6) if close else 0
            ax.annotate(f"{y1:.1f} ({round(y1 - y0, 1) + 0:+.1f})", (e, y1), textcoords="offset points", xytext=(10, dy), va="center", fontsize=8,
                        color=color, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9), zorder=5)
            arrow(ax, e, y0, y1, color)
    ax.set_ylabel("pass@k (%)")
    ax.set_title("Mean pass@k (filled: SFT final checkpoint; hollow: after RL from it)", fontsize=10.5)
    ax.grid(alpha=0.3)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    for name in BENCHES:
        color = f"C{list(BENCHMARKS).index(name)}"  # same colours as the accuracy plot
        ax.plot(xs, [100 * sft[e][name][0] for e in xs], "o-", color=color, ms=4, label=f"{name} (pass@{ks[name]})")
        for e, r in rl.items():
            y0, y1 = 100 * sft[e][name][0], 100 * r[name][0]
            ax.plot([e], [y1], "o", color=color, ms=7, mfc="white", mew=1.5)
            arrow(ax, e, y0, y1, color, MIN_ARROW_BENCH)
    ax.plot([], [], "o", color="gray", mfc="white", mew=1.5, label=f"after {rl_label}")
    ax.set_ylabel("pass@k (%)")
    ax.set_title("Per-benchmark pass@k (LiveCodeBench left out: no per-repeat results for the SFT checkpoints)", fontsize=10.5)
    ax.legend(fontsize=8, ncol=3, loc="lower right")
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
        five, m4 = pk_means(sft[e])
        line = f"  SFT {e} ep: pass@k mean5 {five:5.1f}  math4 {m4:5.1f}  " + " ".join(f"{b[:6]} {100 * sft[e][b][0]:5.1f}" for b in BENCHES)
        if e in rl:
            r5, rm4 = pk_means(rl[e])
            line += f"\n      -> RL: mean5 {r5:5.1f} ({r5 - five:+.1f})  math4 {rm4:5.1f} ({rm4 - m4:+.1f})  " + \
                " ".join(f"{b[:6]} {100 * rl[e][b][0]:5.1f}" for b in BENCHES)
        print(line)


if __name__ == "__main__":
    main()
