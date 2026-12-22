"""Horizontal bar chart of the final $500 checkpoints of each SFT/RL allocation (temp 0.6), plus the untrained
base model: MATH-500 mean@4, val mean@8, val pass@8. Colors are fixed per allocation across models
(pure RL orange, pure SFT blue, mixes gray, base light gray); a star marks the best score in each panel.

    python -m src.plot_alloc_bars                 # both models
    python -m src.plot_alloc_bars llama-3.2-3b    # -> reports/llama-3.2-3b-sft2rl/alloc_bars.png
    python -m src.plot_alloc_bars qwen3-1.7b      # -> reports/qwen3-1.7b-sft2rl/alloc_bars.png
    python -m src.plot_alloc_bars qwen3-4b        # -> reports/qwen3-4b-sft2rl/alloc_bars.png
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "eval_results"
RL, SFT, MIX, BASE = "#E8703A", "#3D78D6", "#8C8C8C", "#C8C8C8"
MODELS = {  # model -> (title, runs top to bottom (base, pure SFT, 75/25, 50/50, 25/75, pure RL): label, eval tag, color)
    "llama-3.2-3b": ("Llama-3.2-3B", [
        ("Base (no training)", "llama-3.2-3b/base", BASE),
        ("Pure SFT", "llama-3.2-3b/sft_open_r1_class@1.0_best", SFT),
        ("75 / 25", "llama-3.2-3b-sft2rl/rl_sft75_rl25_step_64", MIX),
        ("50 / 50", "llama-3.2-3b-sft2rl/rl_sft50_rl50_step_129", MIX),
        ("25 / 75", "llama-3.2-3b-sft2rl/rl_sft25_rl75_step_298", MIX),
        ("Pure RL", "llama-3.2-3b/rl_main_step_1510", RL),
    ]),
    "qwen3-4b": ("Qwen3-4B", [
        ("Base (no training)", "qwen3-4b/base", BASE),
        ("Pure SFT", "qwen3-4b/sft_open_r1_class@1.0_best", SFT),
        ("75 / 25", "qwen3-4b-sft2rl/rl_sft75_rl25_step_65", MIX),
        ("50 / 50", "qwen3-4b-sft2rl/rl_sft50_rl50_step_129", MIX),
        ("25 / 75", "qwen3-4b-sft2rl/rl_sft25_rl75_step_191", MIX),
        ("Pure RL", "qwen3-4b/rl_main_step_300", RL),
    ]),
    "qwen3-1.7b": ("Qwen3-1.7B", [
        ("Base (no training)", "qwen3-1.7b/base", BASE),
        ("Pure SFT", "qwen3-1.7b/sft_open_r1_class@1.0_best", SFT),
        ("75 / 25", "qwen3-1.7b-sft2rl/rl_sft75_rl25_step_66", MIX),
        ("50 / 50", "qwen3-1.7b-sft2rl/rl_sft50_rl50_step_163", MIX),
        ("25 / 75", "qwen3-1.7b-sft2rl/rl_sft25_rl75_step_240", MIX),
        ("Pure RL", "qwen3-1.7b/rl_main_step_522", RL),
    ]),
}
PANELS = [("math500", "mean@4", "MATH-500 accuracy"), ("val", "mean@8", "Val mean@8"), ("val", "pass@8", "Val pass@8")]


def plot(model):
    title, runs = MODELS[model]
    sets = [json.load(open(E / tag / "summary.json"))["sets"] for _, tag, _ in runs]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), sharey=True)
    y = list(range(len(runs)))[::-1]
    for ax, (s, m, xlabel) in zip(axes, PANELS):
        vals = [x[s][m] for x in sets]
        ax.barh(y, vals, height=0.65, color=[c for *_, c in runs])
        xmax, best = max(vals) * 1.25, max(vals)
        for yi, v in zip(y, vals):
            ax.text(v + xmax * 0.015, yi, f"{v:.3f}" + (" ★" if v == best else ""), va="center", fontsize=13,
                    fontweight="bold" if v == best else "normal")
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.set_xlabel(xlabel, fontsize=14)
        ax.tick_params(labelsize=12)
        ax.grid(axis="x", color="#E5E5E5")
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(y, [r[0] for r in runs], fontsize=14)
    axes[0].set_ylabel("SFT / RL share of $500", fontsize=14)
    fig.suptitle(f"{title}, final checkpoint at $500 (temp 0.6)", fontsize=15)
    fig.tight_layout()
    out = ROOT / f"reports/{model}-sft2rl/alloc_bars.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    for m in sys.argv[1:] or MODELS:
        plot(m)
