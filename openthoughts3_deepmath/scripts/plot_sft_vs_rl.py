# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Plot eval accuracy against SFT training step, and for each SFT checkpoint an RL run started from,
that run's accuracy after --rl-step RL steps drawn straight above (or below) the SFT point, joined
by an arrow labelled with the change.

    uv run scripts/plot_sft_vs_rl.py Qwen3-4B-Base --stage grpo_deepmath_dapo
    uv run scripts/plot_sft_vs_rl.py Qwen3-4B-Base --stage grpo_deepmath_dapo --rl-step 50

Reads eval.sh results as scripts/plot_eval_vs_rl_steps.py does:
  <model>                              the untrained model, SFT step 0 (only with --untrained; no RL point)
  <model>-sft-step<N>                  SFT checkpoints (-local re-evals under other names are skipped)
  <model>-sft<N>-<stage>-step<rl-step> the RL checkpoint started from SFT step N
and writes eval_analysis/<stage>/<model>_sft_vs_<stage>-step<rl-step>.png with three panels sharing the
SFT-step axis: the mean over the six benchmarks and over the four math ones (AIME24, AIME25, AMC23,
MATH500), each benchmark's accuracy, and the SFT run's val/loss. SFT points are filled markers on lines, RL points hollow circles,
labelled in the top panel with their accuracy and the change from SFT; changes under MIN_ARROW points
(MIN_ARROW_BENCH for single benchmarks) get no arrow.
"""

import argparse
import glob
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_eval_vs_rl_steps import BENCHMARKS, MATH4, RESULT_DIRS, ROOT, load_scores
from plot_eval_vs_steps import load_val_loss

MIN_ARROW = 1.0  # points; smaller SFT -> RL changes in the means are within eval noise and get no arrow
MIN_ARROW_BENCH = 4.0  # the same for single benchmarks, which are noisier (and shorter arrows hide behind the markers)


def means(scores):
    """(six-benchmark mean, math4 mean) in points, None where benchmarks are missing."""
    six = 100 * sum(scores.values()) / len(scores) if len(scores) == len(BENCHMARKS) else None
    m4 = 100 * sum(scores[n] for n in MATH4) / len(MATH4) if all(n in scores for n in MATH4) else None
    return six, m4


def arrow(ax, x, y0, y1, color, min_len=MIN_ARROW):
    if abs(y1 - y0) >= min_len:
        ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="->", color=color, lw=1.3, shrinkA=4, shrinkB=5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--stage", default="grpo_deepmath_dapo")
    p.add_argument("--rl-step", type=int, default=100)
    p.add_argument("--untrained", action="store_true", help="also plot the untrained model at SFT step 0 (writes ..._with-untrained.png)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or ROOT / "eval_analysis" / args.stage / f"{args.model}_sft_vs_{args.stage}-step{args.rl_step}{'_with-untrained' if args.untrained else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    sft = {}
    if args.untrained and (s := load_scores(args.model)):
        sft[0] = s
    names = {Path(x).name for d in RESULT_DIRS for x in glob.glob(str(d / f"{args.model}-sft-step*"))}
    for name in names:
        if m := re.fullmatch(rf"{re.escape(args.model)}-sft-step(\d+)", name):
            if s := load_scores(name):
                sft[int(m.group(1))] = s
    sft = dict(sorted(sft.items()))
    rl = {}
    for step in sft:
        if step and (s := load_scores(f"{args.model}-sft{step}-{args.stage}-step{args.rl_step}")):
            rl[step] = s
    rl_label = f"{args.stage} step {args.rl_step}"

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.6]})
    fig.suptitle(f"{args.model}: eval accuracy vs SFT step, and after {args.rl_step} {args.stage} steps from each SFT start", fontsize=12)

    first_trained = min(s for s in sft if s)
    ax = axes[0]
    for idx, (name, color, mk) in enumerate([("mean of 6 benchmarks", "C3", "o"), ("mean of 4 math benchmarks", "C0", "s")]):
        xs = [s for s in sft if means(sft[s])[idx] is not None]
        ys = [means(sft[s])[idx] for s in xs]
        ax.plot(xs, ys, f"{mk}-", color=color, lw=2, label=f"SFT, {name}")
        for x, y in zip(xs, ys):
            below = x in rl and means(rl[x])[idx] is not None and means(rl[x])[idx] < y  # RL circle sits under the point
            if 0 in sft and x in (0, first_trained):  # beside the point, off the steep line between the two
                ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(-8, 0) if not x else (7, -9), ha="right" if not x else "left", va="center", fontsize=8, color=color)
            else:
                ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7 if below else -13), ha="center", fontsize=8, color=color)
        first = True
        for s, r in rl.items():
            y0, y1 = means(sft[s])[idx], means(r)[idx]
            if y0 is None or y1 is None:
                continue
            ax.plot([s], [y1], "o", color=color, ms=9, mfc="white", mew=2, label=f"after {rl_label}, {name}" if first else None)
            ax.annotate(f"{y1:.1f} ({round(y1 - y0, 1) + 0:+.1f})", (s, y1), textcoords="offset points", xytext=(8, 0), va="center", fontsize=8, color=color, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9), zorder=5)
            arrow(ax, s, y0, y1, color)
            first = False
    ax.grid(alpha=0.3)
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Mean eval accuracy", fontsize=11)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    for i, name in enumerate(BENCHMARKS):
        color = f"C{i}"
        xs = [s for s in sft if name in sft[s]]
        ax.plot(xs, [100 * sft[s][name] for s in xs], "o-", color=color, ms=4, label=name)
        for s, r in rl.items():
            if name in r and name in sft[s]:
                y0, y1 = 100 * sft[s][name], 100 * r[name]
                ax.plot([s], [y1], "o", color=color, ms=7, mfc="white", mew=1.5)
                arrow(ax, s, y0, y1, color, MIN_ARROW_BENCH)
    ax.plot([], [], "o", color="gray", mfc="white", mew=1.5, label=f"after {rl_label}")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Per-benchmark accuracy (filled: SFT; hollow: after RL from that SFT step)", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[2]
    _, val = load_val_loss(args.model)
    first = min(s for s in sft if s)  # the untrained model (step 0) has no val loss
    val = {s: v["loss"] for s, v in val.items() if first - 50 <= s <= max(sft)}
    if val:
        ax.plot(list(val), list(val.values()), "-", color="black", lw=1.5, label="SFT val loss")
        for s in [s for s in sft if s]:  # val/loss is logged every 100 steps: mark each SFT checkpoint at the nearest logged step
            v = val[min(val, key=lambda t: abs(t - s))]
            ax.plot([s], [v], "o", color="black", ms=4)
            ax.annotate(f"{v:.3f}", (s, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.12 * (hi - lo))
    ax.set_ylabel("val loss")
    ax.set_title("SFT validation loss", fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlabel("SFT training step" + ("  (step 0: untrained model)" if 0 in sft else ""))
    ax.set_xticks(list(sft))
    ax.tick_params(axis="x", labelrotation=45)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    for s, v in sft.items():
        six, m4 = means(v)
        line = f"  SFT {s:5d}: mean {six:5.1f}  math4 {m4:5.1f}" if six is not None else f"  SFT {s:5d}: (incomplete)"
        if s in rl:
            rsix, rm4 = means(rl[s])
            line += f"   -> RL: mean {rsix:5.1f} ({rsix - six:+.1f})  math4 {rm4:5.1f} ({rm4 - m4:+.1f})" if rsix is not None and six is not None else "   -> RL: (incomplete)"
        print(line)


if __name__ == "__main__":
    main()
