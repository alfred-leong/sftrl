# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Plot an SFT run's training and validation losses from its metrics file, up to the latest step.

    uv run scripts/plot_sft_metrics.py checkpoints/sft/Qwen3-4B-Base            # latest metrics_*.jsonl there
    uv run scripts/plot_sft_metrics.py checkpoints/sft/Qwen3-4B-Base/metrics_20261008-201000.jsonl
    uv run scripts/plot_sft_metrics.py <metrics> --smooth 100 --total-steps 6250 --out /tmp/sft.png

uv runs this in a throwaway environment with matplotlib (the training envs are pinned and do not
have it). Safe to run while training writes the file: a half-written last line is ignored.

Writes one PNG (default: next to the metrics file, <metrics name>.png) with four panels:
  1. train/loss per step (faint) and its rolling mean, with val/loss on top
  2. change in val/loss since the first validation, per domain (math, code, science) and
     overall; the legend gives each one's current value
  3. learning rate
  4. grad norm per step (log scale) and its rolling median
and prints a short summary of the latest values. The title gives the step out of --total-steps and
the estimated time left, from the run's average pace so far (the file's last write since the start
time in its name, so validation and checkpoint saves are included).
"""

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

# Reference palette (light mode): categorical slots in fixed order, recessive chrome.
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DOMAIN_COLORS = {"math": BLUE, "code": ORANGE, "science": AQUA}


def find_metrics(path: Path) -> Path:
    if path.is_dir():
        files = sorted(path.glob("metrics_*.jsonl"))
        if not files:
            sys.exit(f"no metrics_*.jsonl in {path}")
        return files[-1]
    return path


def load(path: Path):
    train, val = {}, {}
    with open(path) as f:
        for line in f:
            if not line.endswith("\n"):
                break  # line still being written
            row = json.loads(line)
            step, data = row["step"], row["data"]
            if "train/loss" in data:
                train[step] = data
            if "val/loss" in data:
                val[step] = data
    return train, val


def fmt_hours(seconds: float) -> str:
    if seconds != seconds:  # nan
        return "?"
    h = seconds / 3600
    return f"{h / 24:.1f} days" if h >= 48 else f"{h:.1f} h"


def progress(step: int, total: int, sec_per_step: float) -> str:
    """'step 3763 of 6250, ~2.1 days left' (or 'done')."""
    left = max(total - step, 0)
    if left == 0:
        return f"step {step} of {total}, done"
    return f"step {step} of {total}, ~{fmt_hours(left * sec_per_step)} left ({sec_per_step / 60:.1f} min/step)"


def wall_sec_per_step(path: Path, last_step: int) -> float:
    """Average seconds per step since the run started (metrics_<YYYYmmdd-HHMMSS>.jsonl)."""
    try:
        start = datetime.strptime(path.stem.removeprefix("metrics_"), "%Y%m%d-%H%M%S").timestamp()
    except ValueError:
        return float("nan")
    return (path.stat().st_mtime - start) / last_step if last_step else float("nan")


def rolling(values, window, fn):
    out = []
    for i in range(len(values)):
        out.append(fn(values[max(0, i - window + 1) : i + 1]))
    return out


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_xlabel("step", color=INK_2, fontsize=9)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metrics", type=Path, help="metrics_*.jsonl, or a run directory (uses the latest one)")
    p.add_argument("--smooth", type=int, default=50, help="rolling window in steps for train loss and grad norm")
    p.add_argument("--total-steps", type=int, default=6250, help="steps in the run, for the ETA (default: 2 epochs of data/sft at batch 128 = 6250)")
    p.add_argument("--out", type=Path, help="output PNG (default: next to the metrics file)")
    args = p.parse_args()

    path = find_metrics(args.metrics)
    train, val = load(path)
    if not train:
        sys.exit(f"no training steps in {path} yet")
    out = args.out or path.with_suffix(".png")

    steps = sorted(train)
    loss = [train[s]["train/loss"] for s in steps]
    loss_avg = rolling(loss, args.smooth, lambda w: sum(w) / len(w))
    lr = [train[s].get("train/lr", float("nan")) for s in steps]
    gn = [train[s].get("train/grad_norm", float("nan")) for s in steps]
    gn_med = rolling(gn, args.smooth, statistics.median)
    vsteps = sorted(val)
    vloss = [val[s]["val/loss"] for s in vsteps]
    domains = [d for d in DOMAIN_COLORS if any(f"val/loss_{d}" in val[s] for s in vsteps)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), facecolor=SURFACE)
    status = progress(steps[-1], args.total_steps, wall_sec_per_step(path, steps[-1]))
    fig.suptitle(f"SFT {path.parent.name}: {status}", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.945, str(path), color=INK_2, fontsize=8, ha="left")

    # 1. train loss + val loss
    ax = axes[0, 0]
    style(ax, "Loss (y-axis starts after warmup)" if len(steps) > 4 * args.smooth else "Loss")
    ax.plot(steps, loss, color=BLUE, alpha=0.18, linewidth=0.8)
    ax.plot(steps, loss_avg, color=BLUE, linewidth=2, label=f"train, {args.smooth}-step mean ({loss_avg[-1]:.4f})")
    if vsteps:
        ax.plot(vsteps, vloss, color=ORANGE, linewidth=2, marker="o", markersize=5, label=f"validation ({vloss[-1]:.4f})")
    # Keep the early warmup spike from flattening the rest of the curve.
    if len(steps) > 4 * args.smooth:
        lo = min(min(loss_avg), min(vloss) if vloss else 9e9)
        hi = max(max(loss_avg[args.smooth :]), max(vloss) if vloss else 0)
        pad = (hi - lo) * 0.15
        ax.set_ylim(lo - pad, hi + pad)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)

    # 2. val loss per domain, as change since the first validation (the domains sit at very
    # different levels, so absolute curves look flat on a shared axis)
    ax = axes[0, 1]
    style(ax, f"Validation loss by domain: change since step {vsteps[0]}" if vsteps else "Validation loss by domain")
    if vsteps:
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.plot(vsteps, [v - vloss[0] for v in vloss], color=INK_2, linewidth=1.5, linestyle="--",
                label=f"all 200: now {vloss[-1]:.4f} ({vloss[-1] - vloss[0]:+.4f})")
        for d in domains:
            pts = [(s, val[s][f"val/loss_{d}"]) for s in vsteps if f"val/loss_{d}" in val[s]]
            xs, ys = zip(*pts)
            ax.plot(xs, [y - ys[0] for y in ys], color=DOMAIN_COLORS[d], linewidth=2, marker="o", markersize=4,
                    label=f"{d}: now {ys[-1]:.4f} ({ys[-1] - ys[0]:+.4f})")
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    else:
        ax.text(0.5, 0.5, "no validation yet", transform=ax.transAxes, ha="center", color=INK_2)

    # 3. learning rate
    ax = axes[1, 0]
    style(ax, "Learning rate")
    ax.plot(steps, lr, color=BLUE, linewidth=2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0e}" if v else "0"))
    ax.annotate(f"{lr[-1]:.3g}", (steps[-1], lr[-1]), textcoords="offset points", xytext=(4, 4), color=INK, fontsize=9)

    # 4. grad norm
    ax = axes[1, 1]
    style(ax, "Gradient norm (log scale)")
    ax.plot(steps, gn, color=BLUE, alpha=0.25, linewidth=0.8)
    ax.plot(steps, gn_med, color=BLUE, linewidth=2, label=f"{args.smooth}-step median ({gn_med[-1]:.3f})")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=120, facecolor=SURFACE)

    print(f"{path}: {len(steps)} train steps, {len(vsteps)} validations")
    print(f"  {status}")
    print(f"  train/loss {args.smooth}-step mean {loss_avg[-1]:.4f}   lr {lr[-1]:.3g}   grad_norm median {gn_med[-1]:.3f}")
    if vsteps:
        s = vsteps[-1]
        parts = [f"val/loss {val[s]['val/loss']:.4f}"] + [f"{d} {val[s][f'val/loss_{d}']:.4f}" for d in domains if f"val/loss_{d}" in val[s]]
        print(f"  step {s}: " + "   ".join(parts))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
