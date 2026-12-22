# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
pass@k version of scripts/plot_sft_vs_rl.py: pass@k against SFT training step, and for each SFT checkpoint an
RL run started from, that run's pass@k after --rl-step RL steps drawn above (or below) the SFT point. k is every
sample the eval draws per question: 10 for AIME24, AIME25 and AMC23, 3 for GPQADiamond and LiveCodeBenchv5, 1
for MATH500 (its pass@1 is its accuracy). pass@k is the share of questions solved by at least one of the k
samples, so with the mean accuracy (plot_sft_vs_rl.py) it shows whether RL raises what the model can solve or
only how reliably it solves it (sharpening: mean up, pass@k flat or down).

    uv run scripts/plot_sft_vs_rl_passk.py Qwen3-4B-Base --stage grpo_deepmath_dapo [--untrained]

Needs results.<task>.per_question_correct (saved by evalchemy since 2026-11-07, or added to older results by
scripts/backfill_per_question_correct.py), read from eval_results*/<name>-passk (re-evals by
logs/eval/passk_evals.sh), else <name>, <name>-local, <name>-rerun. Points missing a benchmark are left out of
the means. Writes eval_analysis/<stage>/<model>_sft_vs_<stage>-step<rl-step>_passk[_with-untrained].png with two
panels: the mean pass@k over the six benchmarks and over the four math ones, and each benchmark's pass@k.
"""

import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_eval_vs_rl_steps import BENCHMARKS, RESULT_DIRS, ROOT, load_scores
from plot_sft_vs_rl import arrow, means

SUFFIXES = ["-passk", "", "-local", "-rerun"]  # first with a benchmark's per-question results wins


def load_passk(name: str):
    """{benchmark: (pass@k, k, mean accuracy of the same samples)} for name; MATH500 from its accuracy."""
    out = {}
    for suffix in SUFFIXES:
        files = [f for d in RESULT_DIRS for f in glob.glob(str(d / f"{name}{suffix}" / "**" / "results_*.json"), recursive=True)]
        for f in sorted(files, key=lambda f: Path(f).name, reverse=True):  # newest first
            for b, (key, _) in BENCHMARKS.items():
                r = json.load(open(f))["results"].get(key)
                if b in out or not r or "per_question_correct" not in r:
                    continue
                q = r["per_question_correct"]
                out[b] = (sum(any(x) for x in q) / len(q), len(q[0]), sum(map(sum, q)) / sum(map(len, q)))
    if "MATH500" not in out and (s := load_scores(name)) and "MATH500" in s:
        out["MATH500"] = (s["MATH500"], 1, s["MATH500"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--stage", default="grpo_deepmath_dapo")
    p.add_argument("--rl-step", type=int, default=100)
    p.add_argument("--untrained", action="store_true", help="also plot the untrained model at SFT step 0")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or ROOT / "eval_analysis" / args.stage / f"{args.model}_sft_vs_{args.stage}-step{args.rl_step}_passk{'_with-untrained' if args.untrained else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    steps = sorted({int(m.group(1)) for d in RESULT_DIRS for x in glob.glob(str(d / f"{args.model}-sft-step*"))
                    if (m := re.fullmatch(rf"{re.escape(args.model)}-sft-step(\d+)(-passk|-local|-rerun)?", Path(x).name))})
    full = {s: load_passk(f"{args.model}-sft-step{s}") for s in steps}
    if args.untrained:
        full[0] = load_passk(args.model)
    full = {s: v for s, v in sorted(full.items()) if v}
    rl_full = {s: v for s in full if s and (v := load_passk(f"{args.model}-sft{s}-{args.stage}-step{args.rl_step}"))}
    sft = {s: {b: x[0] for b, x in v.items()} for s, v in full.items()}
    rl = {s: {b: x[0] for b, x in v.items()} for s, v in rl_full.items()}
    ks = {b: x[1] for v in [*full.values(), *rl_full.values()] for b, x in v.items()}
    rl_label = f"{args.stage} step {args.rl_step}"

    fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [3, 3]})
    fig.suptitle(f"{args.model}: pass@k vs SFT step, and after {args.rl_step} {args.stage} steps from each SFT start\n"
                 f"(k = samples per question: {', '.join(f'{b} {ks[b]}' for b in BENCHMARKS if b in ks)})", fontsize=11)

    ax = axes[0]
    for idx, (name, color, mk) in enumerate([("mean pass@k of 6 benchmarks", "C3", "o"), ("mean pass@k of 4 math benchmarks", "C0", "s")]):
        xs = [s for s in sft if means(sft[s])[idx] is not None]
        ys = [means(sft[s])[idx] for s in xs]
        ax.plot(xs, ys, f"{mk}-", color=color, lw=2, label=f"SFT, {name}")
        for x, y in zip(xs, ys):
            below = x in rl and means(rl[x])[idx] is not None and means(rl[x])[idx] < y
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7 if below else -13), ha="center", fontsize=8, color=color)
        first = True
        for s, r in rl.items():
            y0, y1 = means(sft[s])[idx] if s in xs else None, means(r)[idx]
            if y0 is None or y1 is None:
                continue
            ax.plot([s], [y1], "o", color=color, ms=9, mfc="white", mew=2, label=f"after {rl_label}, {name}" if first else None)
            ax.annotate(f"{y1:.1f} ({round(y1 - y0, 1) + 0:+.1f})", (s, y1), textcoords="offset points", xytext=(8, 0), va="center", fontsize=8, color=color, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9), zorder=5)
            arrow(ax, s, y0, y1, color)
            first = False
    ax.grid(alpha=0.3)
    ax.set_ylabel("pass@k (%)")
    ax.set_title("Mean pass@k (points with all benchmarks)", fontsize=11)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    for i, name in enumerate(BENCHMARKS):
        color = f"C{i}"
        xs = [s for s in sft if name in sft[s]]
        ax.plot(xs, [100 * sft[s][name] for s in xs], "o-", color=color, ms=4, label=f"{name} (pass@{ks.get(name, '?')})")
        for s, r in rl.items():
            if name in r and name in sft[s]:
                y0, y1 = 100 * sft[s][name], 100 * r[name]
                ax.plot([s], [y1], "o", color=color, ms=7, mfc="white", mew=1.5)
                arrow(ax, s, y0, y1, color, 4.0)
    ax.plot([], [], "o", color="gray", mfc="white", mew=1.5, label=f"after {rl_label}")
    ax.set_ylabel("pass@k (%)")
    ax.set_title("Per-benchmark pass@k (filled: SFT; hollow: after RL from that SFT step)", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_xlabel("SFT training step" + ("  (step 0: untrained model)" if 0 in sft else ""))
    ax.set_xticks(list(sft))
    ax.tick_params(axis="x", labelrotation=45)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    for s, v in full.items():
        row = lambda v: "  ".join(f"{b} {100 * x[0]:5.1f}/{100 * x[2]:5.1f}" for b, x in v.items())
        print(f"  SFT {s:5d}: {row(v)}")
        if s in rl_full:
            print(f"   -> RL   : {row(rl_full[s])}")
    print("  (pass@k / mean accuracy of the same samples)")


if __name__ == "__main__":
    main()
