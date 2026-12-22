# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Plot a GRPO run's key metrics from its metrics file, up to the latest step.

    uv run scripts/plot_grpo_metrics.py checkpoints/grpo/Qwen3-4B-Base/1563          # every metrics_*.jsonl there, merged
    uv run scripts/plot_grpo_metrics.py checkpoints/grpo/Qwen3-4B-Base/1563/metrics_20261010-093334.jsonl
    uv run scripts/plot_grpo_metrics.py <metrics> --smooth 10 --total-steps 274 --out /tmp/grpo.png

Same conventions as scripts/plot_sft_metrics.py (uv supplies matplotlib; a half-written last line
is ignored). Given a run directory, it merges all its metrics_*.jsonl (a run resumed in parts writes one per
part; for a step in several files the newest file wins). Writes one PNG (default: next to the metrics file, <metrics name>.png) with six
panels, each per step plus a rolling mean:
  1. reward (critic/score/mean; for DAPO runs, also the estimated mean over all drawn groups, filtered
     ones included: see with_drawn_score): 1 for a correct boxed answer, -0.1 for no answer / cut off
     (grpo_deepmath / grpo_deepmath_dapo runs, detected from the path: +1 correct / -1 otherwise, plus the
     overlong penalty down to -1; see scripts/deepmath_reward.py)
  2. response length (mean and max) against the rollout cap
  3. share of rollouts cut at the length cap (response_length/clip_ratio)
  4. actor grad norm (log scale)
  5. training-vs-rollout mismatch: mean importance weight pi_theta / pi_vllm (should stay ~1)
  6. time per step, split into generation and actor update
  7-8. for DAPO runs (training/filter_groups/* logged by scripts/dapo_replay_buffer.py): prompts drawn per
     step against the 128 groups kept, and the share of drawn groups filtered (all right / all wrong)
and prints the latest values. The title gives the step out of --total-steps and the estimated time
left, from the mean step time over the last --smooth steps.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

# Shared palette and helpers (this script's directory is on sys.path when run directly).
from plot_sft_metrics import BLUE, INK, INK_2, ORANGE, SURFACE, find_metrics, progress, rolling, style  # noqa: E402


def load(path: Path) -> dict[int, dict]:
    rows = {}
    with open(path) as f:
        for line in f:
            if not line.endswith("\n"):
                break  # line still being written
            row = json.loads(line)
            if "critic/score/mean" in row["data"]:
                rows[row["step"]] = with_drawn_score(row["data"])
    return rows


DRAWN_SCORE = "derived/drawn_score_mean"


def with_drawn_score(d):
    """Add DRAWN_SCORE for DAPO steps: the mean reward over every prompt group drawn that step, filtered
    ones included. critic/score/mean covers only the mixed groups (kept + discarded surplus, taking the
    kept groups' mean for the surplus); an all-correct group scores +1 and an all-wrong one -1, ignoring
    the overlong penalty inside filtered groups (rollouts that long are ~0.1%), so this slightly overstates it."""
    f = "training/filter_groups/"
    if f + "same_score_share" in d:
        d[DRAWN_SCORE] = (1 - d[f + "same_score_share"]) * d["critic/score/mean"] + d[f + "all_correct_share"] - d[f + "all_wrong_share"]
    return d


def series(rows, key):
    steps = [s for s in sorted(rows) if key in rows[s]]
    return steps, [rows[s][key] for s in steps]


def plot_metric(ax, rows, key, label, window, fmt="{:.3f}", scale=1.0, color=BLUE):
    steps, ys = series(rows, key)
    ys = [y * scale for y in ys]
    if not steps:
        ax.text(0.5, 0.5, f"no {key}", transform=ax.transAxes, ha="center", color=INK_2)
        return None
    avg = rolling(ys, window, lambda w: sum(w) / len(w))
    ax.plot(steps, ys, color=color, alpha=0.3, linewidth=1, marker="o", markersize=3)
    ax.plot(steps, avg, color=color, linewidth=2, label=f"{label}, {window}-step mean ({fmt.format(avg[-1])})")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    return avg[-1]


def recent_sec_per_step(rows, window):
    _, step_s = series(rows, "timing_s/step")
    recent = step_s[-window:]
    return sum(recent) / len(recent) if recent else float("nan")


def plot_lengths(ax, rows, window):
    """Mean response length with its rolling mean, against the longest response seen (the cap)."""
    steps = sorted(rows)
    cap = max(rows[s].get("response_length/max", 0) for s in steps)
    plot_metric(ax, rows, "response_length/mean", "mean", window, fmt="{:,.0f}")
    if cap:
        ax.axhline(cap, color=ORANGE, linewidth=1.5, linestyle="--", label=f"cap ({cap:,.0f})")
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def plot_grad_norm(ax, rows, window):
    plot_metric(ax, rows, "actor/grad_norm", "grad norm", window, fmt="{:.2g}")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def plot_step_time(ax, rows):
    for key, color, label in (("timing_s/step", INK, "total"), ("timing_s/gen", BLUE, "generation"), ("timing_s/update_actor", ORANGE, "actor update")):
        s, ys = series(rows, key)
        if s:
            ys = [y / 60 for y in ys]
            ax.plot(s, ys, color=color, linewidth=2, marker="o", markersize=3, label=f"{label} ({ys[-1]:.1f})")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # headroom for the legend
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left", ncol=3)


def plot_filter_shares(ax, rows):
    for key, color, label in (("training/filter_groups/same_score_share", INK, "filtered (same score)"),
                              ("training/filter_groups/all_correct_share", BLUE, "all correct"),
                              ("training/filter_groups/all_wrong_share", ORANGE, "all wrong")):
        s, ys = series(rows, key)
        if s:
            ys = [100 * y for y in ys]
            ax.plot(s, ys, color=color, linewidth=2, marker="o", markersize=3, label=f"{label} ({ys[-1]:.0f}%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metrics", type=Path, help="metrics_*.jsonl, or a run directory (merges all of them)")
    p.add_argument("--smooth", type=int, default=10, help="rolling window in steps")
    p.add_argument("--total-steps", type=int, default=274, help="steps in the run, for the ETA (default: 1 epoch of grpo_math = 274)")
    p.add_argument("--out", type=Path, help="output PNG (default: next to the metrics file)")
    p.add_argument("--note", default="", help="extra text for the subtitle, e.g. where unlogged steps ran")
    args = p.parse_args()

    path = find_metrics(args.metrics)  # the latest file: default output name and run name
    files = sorted(args.metrics.glob("metrics_*.jsonl")) if args.metrics.is_dir() else [path]
    rows = {}
    for f in files:
        rows.update(load(f))
    if not rows:
        sys.exit(f"no GRPO steps in {path} yet")
    out = args.out or path.with_suffix(".png")
    steps = sorted(rows)
    last = rows[steps[-1]]
    w = args.smooth

    dapo = any("training/filter_groups/drawn_prompts" in r for r in rows.values())
    fig, axes = plt.subplots(4 if dapo else 3, 2, figsize=(13, 14.5 if dapo else 11), facecolor=SURFACE)
    deepmath = any(part.startswith("grpo_deepmath") for part in path.parts)  # grpo_deepmath, grpo_deepmath_dapo
    run = f"{path.parent.parent.name} from SFT step {path.parent.name}" if path.parent.name.isdigit() else path.parent.name
    run = f"DeepMath {run}" if deepmath else run
    status = progress(steps[-1], args.total_steps, recent_sec_per_step(rows, w))
    fig.suptitle(f"GRPO {run}: {status}", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    gaps = [(a + 1, b - 1) for a, b in zip(steps, steps[1:]) if b > a + 1]
    logged = f"steps {steps[0]}-{steps[-1]} logged" + (", missing " + ", ".join(f"{a}-{b}" for a, b in gaps) if gaps else "")
    source = str(path) if len(files) == 1 else f"{path.parent} ({len(files)} metrics files)"
    fig.text(0.01, 0.955, f"{source}   [{logged}{'; ' + args.note if args.note else ''}]", color=INK_2, fontsize=8, ha="left")

    ax = axes[0, 0]
    style(ax, "Reward (+1 correct, -1 otherwise, overlong penalty to -1)" if deepmath else "Reward (1 correct, 0 wrong, -0.1 no answer)")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    plot_metric(ax, rows, "critic/score/mean", "trained groups" if dapo else "mean reward", w)
    if dapo:
        plot_metric(ax, rows, DRAWN_SCORE, "all drawn groups (est.)", w, color=ORANGE)

    ax = axes[0, 1]
    style(ax, "Response length (tokens)")
    plot_lengths(ax, rows, w)

    ax = axes[1, 0]
    style(ax, "Rollouts cut at the length cap (%)")
    plot_metric(ax, rows, "response_length/clip_ratio", "cut", w, fmt="{:.1f}%", scale=100)
    ax.set_ylim(0, 100)

    ax = axes[1, 1]
    style(ax, "Actor grad norm (log scale)")
    plot_grad_norm(ax, rows, w)

    ax = axes[2, 0]
    style(ax, "Mean importance weight pi_theta / pi_vllm (ideal 1)")
    ax.axhline(1, color=INK_2, linewidth=0.8)
    plot_metric(ax, rows, "actor/rollout_corr/rollout_is_mean", "IS weight", w, fmt="{:.4f}")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.4f}"))

    ax = axes[2, 1]
    style(ax, "Time per step (minutes)")
    plot_step_time(ax, rows)

    if dapo:
        ax = axes[3, 0]
        style(ax, "Prompts drawn per step (DAPO group filtering keeps 128)")
        ax.axhline(128, color=INK_2, linewidth=0.8)
        plot_metric(ax, rows, "training/filter_groups/drawn_prompts", "drawn", w, fmt="{:,.0f}")
        ax = axes[3, 1]
        style(ax, "Drawn groups filtered out (%)")
        plot_filter_shares(ax, rows)

    fig.tight_layout(rect=(0, 0, 1, 0.95 if dapo else 0.94))
    fig.savefig(out, dpi=120, facecolor=SURFACE)

    print(f"{source}: {len(steps)} steps ({logged})")
    print(f"  {status}")
    print(
        f"  step {steps[-1]}: reward {last['critic/score/mean']:.4f}   "
        f"response length {last.get('response_length/mean', float('nan')):,.0f}   "
        f"cut at cap {100 * last.get('response_length/clip_ratio', float('nan')):.1f}%   "
        f"IS weight {last.get('actor/rollout_corr/rollout_is_mean', float('nan')):.4f}"
        + (f"   drawn prompts {last.get('training/filter_groups/drawn_prompts', float('nan')):,.0f}"
           f"   filtered {100 * last.get('training/filter_groups/same_score_share', float('nan')):.0f}%"
           f"   reward over drawn {last.get(DRAWN_SCORE, float('nan')):.4f}" if dapo else "")
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
