"""Grouped bars: base model vs pure SFT ($2/M traces, min-val-loss checkpoint) vs pure RL (final GRPO
checkpoint at $500) for each base model, on MATH-500 mean@4, val mean@8 and val pass@8 (temp 0.6).

    python -m src.plot_pure_bars   # -> reports/pure_sft_vs_rl.png
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "eval_results"
MODELS = [("Qwen3-1.7B", "qwen3-1.7b", "rl_main_step_522"),
          ("Qwen3-4B", "qwen3-4b", "rl_main_step_300"),
          ("Llama-3.2-3B", "llama-3.2-3b", "rl_main_step_1510")]
ARMS = [("base model", "base", "#D0D0D0"),
        ("pure SFT ($500 on traces)", "sft_open_r1_class@1.0_best", "#3D78D6"),
        ("pure RL ($500 on GRPO)", None, "#E8703A")]
PANELS = [("math500", "mean@4", "MATH-500 accuracy"), ("val", "mean@8", "Val mean@8"), ("val", "pass@8", "Val pass@8")]


def score(exp, tag, s, m):
    return json.load(open(E / exp / tag / "summary.json"))["sets"][s][m]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(21, 5.6))
    x = np.arange(len(MODELS))
    w = 0.27
    for pi, (ax, (s, m, ylabel)) in enumerate(zip(axes, PANELS)):
        vals = {}
        for ai, (label, tag, color) in enumerate(ARMS):
            v = [score(exp, tag or rl, s, m) for _, exp, rl in MODELS]
            vals[ai] = v
            bars = ax.bar(x + (ai - 1) * w, v, w, color=color, label=label)
            for b, vi in zip(bars, v):
                ax.text(b.get_x() + w / 2, vi + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=12)
        ax.set_xticks(x, [n for n, *_ in MODELS], fontsize=14)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.tick_params(axis="y", labelsize=13)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if s == "math500":  # Llama: SFT > RL (significant on MATH-500; not on val, see overall_report)
            sft = vals[1][2]
            ax.annotate("Llama: SFT > RL", xy=(x[2], sft + 0.04), xytext=(x[2], sft + 0.28), ha="center",
                        fontsize=14, fontweight="bold", color="#D03030",
                        arrowprops=dict(arrowstyle="->", color="#D03030", lw=1.5))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = ROOT / "reports/pure_sft_vs_rl.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
