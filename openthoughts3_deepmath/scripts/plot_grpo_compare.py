# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Compare GRPO runs' training metrics on shared axes, one line per run (rolling mean; raw per-step values faint):
reward of the trained groups and (estimated, see plot_grpo_metrics.with_drawn_score) of all drawn groups,
response length, the share of drawn prompt groups DAPO filtered out as all correct and as all wrong,
prompts drawn per step (DAPO keeps 128), and time per step.

    uv run scripts/plot_grpo_compare.py                       # the grpo_deepmath_dapo runs from each Qwen3-4B-Base SFT checkpoint
    uv run scripts/plot_grpo_compare.py <run dir>[=label] ... [--smooth 10] [--title ..] [--out x.png]

A run dir holds metrics_*.jsonl (merged as in scripts/plot_grpo_metrics.py); the label defaults to "SFT <dir name>".
Default out: eval_analysis/grpo_deepmath_dapo/Qwen3-4B-Base_grpo_deepmath_dapo_metrics_compare.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_grpo_metrics import DRAWN_SCORE, load  # noqa: E402
from plot_sft_metrics import INK, INK_2, SURFACE, rolling, style  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "training_metrics/grpo_deepmath_dapo/Qwen3-4B-Base"
PANELS = [  # (title, [(key, line style, legend suffix)], scale)
    ("Reward: all drawn prompts (solid, est.) vs trained prompts (dotted)",
     [(DRAWN_SCORE, "-", "all drawn"), ("critic/score/mean", ":", "trained")], 1),
    ("Response length (mean tokens)", [("response_length/mean", "-", "")], 1),
    ("Drawn groups filtered: all correct (%)", [("training/filter_groups/all_correct_share", "-", "")], 100),
    ("Drawn groups filtered: all wrong (%)", [("training/filter_groups/all_wrong_share", "-", "")], 100),
    ("Prompts drawn per step (DAPO keeps 128)", [("training/filter_groups/drawn_prompts", "-", "")], 1),
    ("Time per step (minutes)", [("timing_s/step", "-", "")], 1 / 60),
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run dir[=label]")
    p.add_argument("--smooth", type=int, default=10, help="rolling window in steps")
    p.add_argument("--title", default="GRPO DeepMath DAPO from each Qwen3-4B-Base SFT checkpoint")
    p.add_argument("--out", type=Path, default=ROOT / "eval_analysis/grpo_deepmath_dapo/Qwen3-4B-Base_grpo_deepmath_dapo_metrics_compare.png")
    args = p.parse_args()
    specs = args.runs or [str(d) for d in sorted(DEFAULT.iterdir(), key=lambda d: int(d.name)) if d.name.isdigit()]

    runs = []
    for spec in specs:
        d, _, label = spec.partition("=")
        d = Path(d)
        rows = {}
        for f in sorted(d.glob("metrics_*.jsonl")):
            rows.update(load(f))
        if rows:
            runs.append((label or f"SFT {d.name}", rows))
        else:
            print(f"no metrics in {d}, skipped")

    fig, axes = plt.subplots(3, 2, figsize=(14, 13), facecolor=SURFACE)
    fig.suptitle(f"{args.title} ({args.smooth}-step rolling mean; per-step values faint)",
                 x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    for ax, (title, lines, scale) in zip(axes.flat, PANELS):
        style(ax, title)
        last = {}  # run label -> [legend value per line]
        for key, ls, suffix in lines:
            for i, (label, rows) in enumerate(runs):
                steps = [s for s in sorted(rows) if key in rows[s]]
                ys = [scale * rows[s][key] for s in steps]
                if not steps:
                    continue
                color = f"C{i}"
                ax.plot(steps, ys, color=color, alpha=0.18 if ls == "-" else 0.12, linewidth=0.8, linestyle=ls)
                sm = rolling(ys, args.smooth, lambda v: sum(v) / len(v))
                value = f"{sm[-1]:,.{0 if abs(sm[-1]) >= 100 else 2}f}"
                last.setdefault(label, []).append(value)
                # one legend entry per run, on its first (solid) line, with every line's last value
                ax.plot(steps, sm, color=color, linewidth=2, linestyle=ls, label=f"{label} ({' / '.join(last[label])} at step {steps[-1]})" if len(lines) == 1 else None)
                if len(lines) > 1 and key == lines[-1][0]:
                    ax.plot([], [], color=color, linewidth=2, label=f"{label} ({' / '.join(last[label])}, step {steps[-1]})")
        if len(lines) > 1:  # line-style key, and room under the data for the legend
            for key, ls, suffix in lines:
                ax.plot([], [], color=INK_2, linewidth=2, linestyle=ls, label=suffix + (" (values: " + " / ".join(x[2] for x in lines) + ")" if key == lines[0][0] else ""))
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.45 * (hi - lo), hi)
        key = lines[0][0]
        if key == DRAWN_SCORE:
            ax.axhline(0, color=INK_2, linewidth=0.8)
        if key.endswith("drawn_prompts"):
            ax.axhline(128, color=INK_2, linewidth=0.8)
        if key.endswith("_share"):
            ax.set_ylim(0, None)
        ax.set_xlabel("RL step", color=INK_2)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, **({"loc": "lower right", "ncol": 2} if len(lines) > 1 else {}))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120, facecolor=SURFACE)
    print(f"wrote {args.out}")
    for label, rows in runs:
        def mean(key, lo, hi, scale=1):
            v = [scale * rows[s][key] for s in rows if lo <= s <= hi and key in rows[s]]
            return sum(v) / len(v) if v else float("nan")
        last = max(rows)
        for lo, hi in [(1, 10), (max(1, last - 9), last)]:
            print(f"  {label:9s} steps {lo:3d}-{hi:3d}: reward {mean('critic/score/mean', lo, hi):.3f} (drawn {mean(DRAWN_SCORE, lo, hi):.3f})  length {mean('response_length/mean', lo, hi):,.0f}"
                  f"  all-correct {mean('training/filter_groups/all_correct_share', lo, hi, 100):4.1f}%  all-wrong {mean('training/filter_groups/all_wrong_share', lo, hi, 100):4.1f}%"
                  f"  drawn {mean('training/filter_groups/drawn_prompts', lo, hi):.0f}  {mean('timing_s/step', lo, hi, 1 / 60):.0f} min/step")


if __name__ == "__main__":
    main()
