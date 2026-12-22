# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Plot an on-policy distillation run's key metrics from its metrics file, up to the latest step.

    uv run scripts/plot_opd_metrics.py checkpoints/opd/Qwen3-4B-Base/1563           # latest metrics_*.jsonl there
    uv run scripts/plot_opd_metrics.py checkpoints/opd/Qwen3-4B-Base/1563/metrics_20261011-235516.jsonl
    uv run scripts/plot_opd_metrics.py <metrics> --smooth 10 --total-steps 274 --out /tmp/opd.png

Same conventions as scripts/plot_grpo_metrics.py. Writes one PNG (default: next to the metrics
file, <metrics name>.png) with six panels, each per step plus a rolling mean:
  1. reverse KL to the teacher, nats per token (actor/distillation/loss: the mean of
     log pi_student - log pi_teacher over the student's sampled tokens; the training signal)
  2. math reward of the rollouts (critic/score/mean; logged only, not in the loss)
  3. response length (mean and max) against the rollout cap
  4. share of rollouts cut at the length cap (response_length/clip_ratio)
  5. actor grad norm (log scale)
  6. time per step, split into generation (with teacher scoring) and actor update
and prints the latest values. The title gives the step out of --total-steps and the estimated time
left, from the mean step time over the last --smooth steps.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Shared palette and helpers (this script's directory is on sys.path when run directly).
from plot_grpo_metrics import (  # noqa: E402
    load,
    plot_grad_norm,
    plot_lengths,
    plot_metric,
    plot_step_time,
    recent_sec_per_step,
)
from plot_sft_metrics import INK, INK_2, SURFACE, find_metrics, progress, style  # noqa: E402

KL = "actor/distillation/loss"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metrics", type=Path, help="metrics_*.jsonl, or a run directory (uses the latest one)")
    p.add_argument("--smooth", type=int, default=10, help="rolling window in steps")
    p.add_argument("--total-steps", type=int, default=274, help="steps in the run, for the ETA (default: 1 epoch of grpo_math = 274)")
    p.add_argument("--out", type=Path, help="output PNG (default: next to the metrics file)")
    args = p.parse_args()

    path = find_metrics(args.metrics)
    rows = load(path)
    if not rows:
        sys.exit(f"no OPD steps in {path} yet")
    out = args.out or path.with_suffix(".png")
    steps = sorted(rows)
    last = rows[steps[-1]]
    w = args.smooth

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), facecolor=SURFACE)
    run = f"{path.parent.parent.name} from SFT step {path.parent.name}" if path.parent.name.isdigit() else path.parent.name
    status = progress(steps[-1], args.total_steps, recent_sec_per_step(rows, w))
    fig.suptitle(f"OPD {run}: {status}", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.955, str(path), color=INK_2, fontsize=8, ha="left")

    ax = axes[0, 0]
    style(ax, "Reverse KL to the teacher (nats / token, lower is closer)")
    plot_metric(ax, rows, KL, "KL", w, fmt="{:.3f}")

    ax = axes[0, 1]
    style(ax, "Math reward (1 correct, 0 wrong, -0.1 no answer; logged only)")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    plot_metric(ax, rows, "critic/score/mean", "mean reward", w)

    ax = axes[1, 0]
    style(ax, "Response length (tokens)")
    plot_lengths(ax, rows, w)

    ax = axes[1, 1]
    style(ax, "Rollouts cut at the length cap (%)")
    plot_metric(ax, rows, "response_length/clip_ratio", "cut", w, fmt="{:.1f}%", scale=100)
    ax.set_ylim(0, 100)

    ax = axes[2, 0]
    style(ax, "Actor grad norm (log scale)")
    plot_grad_norm(ax, rows, w)

    ax = axes[2, 1]
    style(ax, "Time per step (minutes)")
    plot_step_time(ax, rows)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=120, facecolor=SURFACE)

    print(f"{path}: {len(steps)} steps")
    print(
        f"  step {steps[-1]}: KL to teacher {last.get(KL, float('nan')):.4f}   "
        f"reward {last['critic/score/mean']:.4f}   "
        f"response length {last.get('response_length/mean', float('nan')):,.0f}   "
        f"cut at cap {100 * last.get('response_length/clip_ratio', float('nan')):.1f}%"
    )
    print(f"  {status}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
