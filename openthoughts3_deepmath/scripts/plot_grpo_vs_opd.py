# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Plot GRPO and OPD eval scores against RL training step, both runs on the same axes, starting from
the SFT checkpoint they were trained from.

    uv run scripts/plot_grpo_vs_opd.py Qwen3-4B-Base 1563   # -> eval_analysis/grpo_vs_opd/Qwen3-4B-Base-sft1563_grpo_vs_opd.png
    uv run scripts/plot_grpo_vs_opd.py Qwen3-4B-Base 1563 --results-dir eval_results_summary --out /tmp/x.png

Reads eval.sh results (all results_*.json of a checkpoint merged, newest run last, as
plot_eval_vs_steps.py does):
  eval_results/<model>-sft-step<init>/            step 0, shared by both runs
  eval_results/<model>-sft<init>-grpo-step<N>/    GRPO on the OpenThoughts math questions (scripts/grpo.sh)
  eval_results/<model>-sft<init>-opd-step<N>/     on-policy distillation (scripts/opd.sh)
(eval_results_summary/ when eval_results/ is missing). DeepMath GRPO (grpo_deepmath) is a
different dataset and is not plotted.
Writes one PNG: the mean over the six benchmarks (only checkpoints with all six results) and over
the four math ones (AIME24, AIME25, AMC23, MATH500), then one panel per benchmark. Prints the table it plots.

Error bars: +-1 standard error of rerunning the eval on the same questions, the spread of the
repeats' accuracies (run_stats, sample std / sqrt(repeats): 10 repeats for AIME24, AIME25 and
AMC23, 3 for GPQADiamond and LiveCodeBenchv5, so the last two are rough). evalchemy's own
accuracy_std_err is the same with the population std, slightly smaller. MATH500 runs once, so it
has no bar. The mean's bar combines the other five, sqrt(sum SE^2) / 6 (the math mean's, the other
three, / 4), so it leaves out MATH500's run-to-run noise. The bars do not cover which questions are in a benchmark; for that and for
checkpoint-vs-checkpoint differences see scripts/eval_paired_bootstrap.py.
"""

import argparse
import glob
import json
import re
from pathlib import Path

import math
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_eval_vs_steps import BENCHMARKS, ROOT

RUNS = {"GRPO": ("grpo", "C0"), "OPD": ("opd", "C1")}


def load_dir(d: str) -> dict:
    """{benchmark: (accuracy, standard error or None)} in accuracy points."""
    res = {}
    for f in sorted(glob.glob(f"{d}/**/results_*.json", recursive=True), key=lambda f: Path(f).name):
        res.update(json.load(open(f))["results"])
    out = {}
    for name, (key, field) in BENCHMARKS.items():
        if key in res:
            accs = [r["accuracy"] for r in res[key].get("run_stats", [])]
            se = 100 * statistics.stdev(accs) / math.sqrt(len(accs)) if len(accs) > 1 else None
            out[name] = (100 * res[key][field], se)
    return out


def load_run(results_dir: Path, model: str, init: str, stage: str) -> dict:
    scores = {0: load_dir(str(results_dir / f"{model}-sft-step{init}"))}
    for d in glob.glob(str(results_dir / f"{model}-sft{init}-{stage}-step*")):
        step = int(re.search(r"-step(\d+)$", d).group(1))
        if s := load_dir(d):
            scores[step] = s
    return dict(sorted(scores.items()))


MATH4 = ["AIME24", "AIME25", "AMC23", "MATH500"]


def mean(s: dict, names=tuple(BENCHMARKS)):
    """(mean accuracy over names, its standard error from the benchmarks that have one), or None."""
    if not all(n in s for n in names):
        return None
    ses = [s[n][1] for n in names if s[n][1] is not None]
    return sum(s[n][0] for n in names) / len(names), math.sqrt(sum(se**2 for se in ses)) / len(names)


def offset(label: str) -> float:
    """Nudge the two runs apart on the step axis so their error bars do not overlap."""
    return -1.5 if label == "GRPO" else 1.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("init", help="SFT step both runs started from")
    p.add_argument("--results-dir", type=Path, help="default: eval_results/, or eval_results_summary/ if that is missing")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    results_dir = args.results_dir or ROOT / ("eval_results" if (ROOT / "eval_results").is_dir() else "eval_results_summary")
    out = args.out or ROOT / "eval_analysis" / "grpo_vs_opd" / f"{args.model}-sft{args.init}_grpo_vs_opd.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = {label: load_run(results_dir, args.model, args.init, stage) for label, (stage, _) in RUNS.items()}

    fig = plt.figure(figsize=(14, 13))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1, 1])
    fig.suptitle(f"{args.model}: GRPO vs OPD from SFT step {args.init} (step 0 = the SFT checkpoint)", fontsize=13)

    ax = fig.add_subplot(gs[0, :])
    for label, (_, color) in RUNS.items():
        pts = {s: m for s, sc in runs[label].items() if (m := mean(sc)) is not None}
        xs = [s + offset(label) for s in pts]
        ax.errorbar(xs, [m for m, _ in pts.values()], yerr=[se for _, se in pts.values()], fmt="o-", color=color,
                    lw=2, capsize=3, label=f"{label}, 6 benchmarks")
        for x, (s, (m, _)) in zip(xs, pts.items()):
            if s:
                ax.annotate(f"{m:.1f}", (x, m), textcoords="offset points", xytext=(5, 3), ha="left", fontsize=8, color=color)
        pts = {s: m for s, sc in runs[label].items() if (m := mean(sc, MATH4)) is not None}
        xs = [s + offset(label) for s in pts]
        ax.errorbar(xs, [m for m, _ in pts.values()], yerr=[se for _, se in pts.values()], fmt="s--", color=color,
                    lw=1.5, capsize=3, label=f"{label}, 4 math benchmarks")
        for x, (s, (m, _)) in zip(xs, pts.items()):
            if s:
                ax.annotate(f"{m:.1f}", (x, m), textcoords="offset points", xytext=(5, 3), ha="left", fontsize=8, color=color)
    for names, tag in ((tuple(BENCHMARKS), "6"), (MATH4, "math4")):
        if (m0 := (mean(runs["GRPO"][0], names) or (None,))[0]) is not None:
            ax.axhline(m0, color="gray", ls=":", lw=1)
            ax.annotate(f"SFT {args.init} {tag}: {m0:.1f}", (0, m0), textcoords="offset points", xytext=(4, -12), fontsize=8, color="gray")
    ax.set_title("Mean accuracy over the six benchmarks and the four math ones (bars: +-1 SE of rerunning, MATH500 excluded)", fontsize=11)
    ax.set_ylabel("accuracy (%)")
    ax.set_xlabel("RL training step")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    for i, name in enumerate(BENCHMARKS):
        ax = fig.add_subplot(gs[1 + i // 3, i % 3])
        for label, (_, color) in RUNS.items():
            steps = [s for s, sc in runs[label].items() if name in sc]
            ys, ses = zip(*(runs[label][s][name] for s in steps))
            ax.errorbar([s + offset(label) for s in steps], ys, yerr=None if ses[0] is None else ses, fmt="o-",
                        color=color, lw=1.5, ms=4, capsize=2, label=label)
        if name in runs["GRPO"][0]:
            ax.axhline(runs["GRPO"][0][name][0], color="gray", ls=":", lw=1)
        ax.set_title(name + ("  (single run, no error bar)" if name == "MATH500" else ""), fontsize=10)
        ax.grid(alpha=0.3)
        if i % 3 == 0:
            ax.set_ylabel("accuracy (%)")
        if i >= 3:
            ax.set_xlabel("RL training step")
        if i == 0:
            ax.legend(fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    pm = lambda v, se: f"{v:5.1f}" + (f"+-{se:.1f}" if se is not None else "      ")
    for label in RUNS:
        print(label)
        for s, sc in runs[label].items():
            m, m4 = mean(sc), mean(sc, MATH4)
            print(f"  step {s:>4}: mean {pm(*m) if m else '  n/a'}  math4 {pm(*m4) if m4 else '  n/a'}  " + "  ".join(f"{n} {pm(*v)}" for n, v in sc.items()))


if __name__ == "__main__":
    main()
