"""Can metrics of the untrained base model tell how to split a $500 budget between SFT and GRPO?

Base features come from data already on disk (no new GPU runs):
  - base evaluation on val (100 problems x 8 samples, temp 0.6, eval_results/<model>/base/samples_val.jsonl)
  - RL-readiness of the base (256 pool problems x 8 rollouts, temp 1.0, eval_results/<exp>-sft2rl/readiness/base),
    only for the two models with a mixed study.
Outcomes per model: pure RL minus pure SFT (open_r1_class traces at $2/M, min-val-loss checkpoint) on val mean@8
at $500, and the best SFT share among the allocations tried.

    <python with matplotlib> -m src.plot_base_predictors
    -> reports/transition_analysis/{base_predictors.png, base_predictors.md}
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "eval_results"
REP = ROOT / "reports/transition_analysis"
INK, INK2, GRID = "#1f1f1f", "#5a5a5a", "#e5e5e5"
RL_C, SFT_C = "#E8703A", "#3D78D6"
MODELS = [  # name, eval dir, mixed-study dir or None, pure RL final tag, pure SFT tag, best SFT share, shares tried
    ("Qwen3-4B", "qwen3-4b", None, "rl_main_step_300", "sft_open_r1_class@1.0_best", 0.5, "0, .25, .5, .75, 1"),
    ("Qwen3-1.7B", "qwen3-1.7b", "qwen3-1.7b-sft2rl", "rl_main_step_522", "sft_open_r1_class@1.0_best", 0.0,
     "0, .25, .5, .75, 1"),
    ("Llama-3.2-3B", "llama-3.2-3b", "llama-3.2-3b-sft2rl", "rl_main_step_1510", "sft_open_r1_class@1.0_best", 0.75,
     "0, .25, .5, .75, 1"),
]


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def val(d, tag):
    return jl(E / d / tag / "summary.json")["sets"]["val"]["mean@8"]


def base_feats(d, mix):
    R = [json.loads(l) for l in open(E / d / "base/samples_val.jsonl")]
    k = len(R[0]["correct"])
    c = [sum(r["correct"]) for r in R]
    corr = [x for r in R for x in r["correct"]]
    fin = [f == "stop" for r in R for f in r["finish"]]
    rd = jl(E / mix / "readiness/base/features.json") if mix else None
    return {
        "acc": sum(corr) / len(corr),
        "signal": sum(0 < x < k for x in c) / len(c),
        "pass": sum(x > 0 for x in c) / len(c),
        "finished": sum(fin) / len(fin),
        "len": sum(l for r in R for l in r["lengths"]) / len(corr),
        "rd_signal": rd["frac_mixed"] if rd else None,
        "rd_entropy": rd["entropy"] if rd else None,
    }


FEATS = [  # key, label, format
    ("acc", "Accuracy (val mean@8, t0.6)", "{:.3f}"),
    ("signal", "Problems with learning signal\n(0 < correct < 8 of 8, val, t0.6)", "{:.2f}"),
    ("pass", "Problems solved at least once\n(val pass@8, t0.6)", "{:.2f}"),
    ("finished", "Responses that finish\n(before 8,192-token cap, val, t0.6)", "{:.2f}"),
    ("len", "Mean response length\n(tokens, val, t0.6)", "{:.0f}"),
    ("rd_signal", "Rollout groups with signal\n(training pool, t1.0)", "{:.3f}"),
    ("rd_entropy", "Entropy (nats/token)\n(training pool, t1.0)", "{:.2f}"),
]


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    rows = []
    for name, d, mix, rl, sft, best, tried in MODELS:
        f = base_feats(d, mix)
        f.update(name=name, rl=val(d, rl), sft=val(d, sft), best=best, tried=tried)
        f["adv"] = f["rl"] - f["sft"]
        rows.append(f)
    color = [RL_C if r["adv"] > 0 else SFT_C for r in rows]

    fig = plt.figure(figsize=(18, 8.6), dpi=150)
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 0.15, 2.3], hspace=0.75, wspace=0.45)
    y = list(range(len(rows)))[::-1]
    for i, (k, label, fmt) in enumerate(FEATS):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        vals = [r[k] for r in rows]
        have = [v is not None for v in vals]
        ax.barh([yi for yi, h in zip(y, have) if h], [v for v in vals if v is not None], height=0.6,
                color=[c for c, h in zip(color, have) if h])
        top = max(v for v in vals if v is not None)
        for yi, v in zip(y, vals):
            ax.text((v if v is not None else 0) + top * 0.03, yi, fmt.format(v) if v is not None else "not measured",
                    va="center", fontsize=9, color=INK if v is not None else INK2,
                    style="normal" if v is not None else "italic")
        ax.set_xlim(0, top * 1.45)
        ax.set_ylim(-0.5, len(rows) - 0.5)
        ax.set_yticks(y, [r["name"] for r in rows] if i % 4 == 0 else [""] * len(rows), fontsize=10)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        style(ax)
    lax = fig.add_subplot(gs[1, 3])
    lax.axis("off")
    for j, (c, t) in enumerate([(RL_C, "pure RL beats pure SFT\n(GRPO from the base wins)"),
                                (SFT_C, "pure SFT beats pure RL\n(SFT first wins; best mix 75/25)")]):
        lax.add_patch(plt.Rectangle((0.02, 0.72 - j * 0.38), 0.12, 0.14, color=c, transform=lax.transAxes))
        lax.text(0.2, 0.79 - j * 0.38, t, transform=lax.transAxes, va="center", fontsize=10, color=INK)

    # right: RL advantage vs base share of problems with learning signal
    ax = fig.add_subplot(gs[:, 5])
    xs = [r["signal"] for r in rows]
    ax.axhline(0, color=INK2, linewidth=1)
    ax.axvspan(0.02, 0.47, color="#f2f2f2", zorder=0)
    ax.text(0.245, 0.035, "no model here:\nthe cross-over is somewhere\nin this range", ha="center", fontsize=10,
            color=INK2, style="italic")
    ax.scatter(xs, [r["adv"] for r in rows], s=160, color=color, edgecolor="white", linewidth=1, zorder=3)
    for r in rows:
        ax.annotate(f"{r['name']}\nRL {r['rl']:.3f} vs SFT {r['sft']:.3f}\nbest SFT share {r['best']:g} "
                    f"(tried {r['tried']})", (r["signal"], r["adv"]), xytext=(-12, -14) if r["signal"] > 0.6 else (12, -4), textcoords="offset points",
                    fontsize=9, color=INK, va="top" if r["adv"] > 0.1 else "center",
                    ha="right" if r["signal"] > 0.6 else "left")
    ax.text(0.99, 0.02, "SFT first better ↓", transform=ax.transAxes, ha="right", fontsize=9, color=SFT_C)
    ax.text(0.99, 0.97, "GRPO from base better ↑", transform=ax.transAxes, ha="right", va="top", fontsize=9,
            color=RL_C)
    ax.set_xlim(-0.03, 0.75)
    ax.set_ylim(-0.08, 0.16)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Base model: share of val problems with learning signal (0 < correct < 8, t0.6)", color=INK2)
    ax.set_ylabel("Pure RL − pure SFT, val mean@8 at \\$500", color=INK2)
    ax.set_title("RL advantage vs. the base model's learning signal (3 models)", fontsize=11, color=INK, loc="left")

    fig.suptitle("Base-model metrics vs. which way to spend \\$500 (left: one panel per metric; colour = which pure arm "
                 "won)", fontsize=14, color=INK, x=0.06, ha="left", y=0.995)
    out = REP / "base_predictors.png"
    fig.savefig(out, bbox_inches="tight")
    print(out)

    f = lambda v, fmt="{:.3f}": "–" if v is None else fmt.format(v)
    md = ["# Base-model metrics as predictors of the SFT / RL split", "",
          "_Generated by `src/plot_base_predictors.py`. Base features: val (100 problems x 8, temp 0.6) from the base "
          "evaluation; rollout features (256 training-pool problems x 8, temp 1.0) from the readiness runs, mixed "
          "studies only. Outcome: val mean@8 at $500, pure RL vs. pure SFT (open_r1_class traces at $2/M, "
          "min-val-loss checkpoint)._", "",
          "| Model | accuracy | problems with signal | pass@8 | finished | mean length | rollout groups with signal (t1.0) "
          "| entropy (t1.0) | pure RL | pure SFT | RL − SFT | best SFT share (tried) |",
          "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|"]
    for r in rows:
        md.append(f"| {r['name']} | {f(r['acc'])} | {f(r['signal'], '{:.2f}')} | {f(r['pass'], '{:.2f}')} | "
                  f"{f(r['finished'], '{:.2f}')} | {f(r['len'], '{:.0f}')} | {f(r['rd_signal'])} | "
                  f"{f(r['rd_entropy'], '{:.2f}')} | {f(r['rl'])} | {f(r['sft'])} | {r['adv']:+.3f} | "
                  f"{r['best']:g} ({r['tried']}) |")
    md += ["", "Plot: `base_predictors.png`.", ""]
    (REP / "base_predictors.md").write_text("\n".join(md))
    print(REP / "base_predictors.md")


if __name__ == "__main__":
    main()
