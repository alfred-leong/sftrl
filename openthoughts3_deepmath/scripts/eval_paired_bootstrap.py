"""
Paired bootstrap confidence intervals for eval score differences between checkpoints, question by
question: GRPO and OPD step N minus the SFT checkpoint they started from, and OPD minus GRPO at
the same step.

    cd third_party/evalchemy && $ENV_ROOT/evalchemy/bin/python ../../scripts/eval_paired_bootstrap.py Qwen3-4B-Base 1563
    # -> eval_analysis/grpo_vs_opd/Qwen3-4B-Base-sft1563_grpo_vs_opd_bootstrap.md
    ... eval_paired_bootstrap.py Qwen3-4B-Base 782 --stages grpo_deepmath_dapo_bs16_lr1e-4 grpo_deepmath_dapo_ot3math_bs16_lr1e-4
    # -> eval_analysis/grpo_deepmath_dapo_bs16_lr1e-4_vs_grpo_deepmath_dapo_ot3math_bs16_lr1e-4/Qwen3-4B-Base-sft782_grpo_deepmath_dapo_bs16_lr1e-4_vs_grpo_deepmath_dapo_ot3math_bs16_lr1e-4_bootstrap.md

--stages (default grpo opd) names the runs; with two stages the last section is the second minus the
first at the same step. --sft-name points at another eval_results/ copy of the SFT checkpoint's evals
(e.g. <model>-sft-step<N>-local, re-evaluated on this machine when only a summary was kept).

Needs the full eval_results/ files (the per-question model answers; eval_results_summary/ drops
them) and evalchemy's env, run from third_party/evalchemy for its answer checker.

Each question's score is its share of correct samples, re-graded with the checks evalchemy's
tasks use (hendrycks_math is_equiv for AIME24, AIME25, AMC23 and MATH500, letter match for
GPQADiamond); the re-graded counts are asserted to equal the run_stats evalchemy reported.
LiveCodeBenchv5 keeps per-question pass/fail for its last repeat only, so its differences use
that one repeat of three (a slightly noisier estimate than the plotted three-repeat average).
A benchmark's difference is the mean over questions of (score B - score A), with the questions
of both checkpoints paired. Each bootstrap resample draws each benchmark's questions with
replacement (N_BOOT times, seed 0); the 95% interval is the 2.5th-97.5th percentile. The mean
over the six benchmarks resamples all six at once; "math4" is the mean over AIME24, AIME25, AMC23 and
MATH500. A checkpoint evaluated on only some benchmarks gets intervals for those (and math4 if it
has all four). Because the questions are resampled, the
interval covers both sampling noise and which questions happen to be in the benchmark.
"""

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from lm_eval.tasks.hendrycks_math.utils import is_equiv

ROOT = Path(__file__).resolve().parent.parent
N_BOOT = 10_000
BENCHMARKS = ["AIME24", "AIME25", "AMC23", "MATH500", "GPQADiamond", "LiveCodeBenchv5"]
MATH4 = BENCHMARKS[:4]
COLUMNS = BENCHMARKS + ["math4", "mean"]


def question_scores(d: str) -> dict:
    """{benchmark: (question ids, per-question share correct)} for one eval_results/<name> dir."""
    res = {}
    for f in sorted(glob.glob(f"{d}/**/results_*.json", recursive=True), key=os.path.basename):
        res.update(json.load(open(f))["results"])
    out = {}
    for task, gold, qid in [("AIME24", "expected_answer", "id"), ("AIME25", "answer", "id"), ("AMC23", "answer", "id")]:
        if task not in res:
            continue
        ex = res[task]["examples"]
        hits = np.array([[is_equiv(str(e[gold]), str(a)) for a in e["model_answers"]] for e in ex], dtype=float)
        assert list(hits.sum(0).astype(int)) == [r["num_solved"] for r in res[task]["run_stats"]], (d, task)
        out[task] = ([str(e[qid]) for e in ex], hits.mean(1))
    if "MATH500" in res:
        ex = res["MATH500"]["examples"]
        hits = np.array([is_equiv(str(e["answer"]), e["model_answer"]) for e in ex], dtype=float)
        assert int(hits.sum()) == res["MATH500"]["num_solved"], (d, "MATH500")
        out["MATH500"] = ([e["unique_id"] for e in ex], hits)
    if "GPQADiamond" in res:
        ex = res["GPQADiamond"]["examples"]
        hits = np.array([[e["answer"] == a for a in e["model_answers"]] for e in ex], dtype=float)
        assert list(hits.sum(0).astype(int)) == [r["num_solved"] for r in res["GPQADiamond"]["run_stats"]], (d, "GPQADiamond")
        out["GPQADiamond"] = ([e["Record ID"] for e in ex], hits.mean(1))
    if "LiveCodeBenchv5" not in res:
        return out
    # No question ids: examples are in question order, identical across checkpoints (checked by
    # difficulty sequence in pair()).
    ex = res["LiveCodeBenchv5"]["examples"]
    assert sum(e["correctness"] for e in ex) == res["LiveCodeBenchv5"]["run_stats"][-1]["num_solved"], (d, "LCB")
    out["LiveCodeBenchv5"] = ([f"{i}:{e['difficulty']}" for i, e in enumerate(ex)], np.array([e["correctness"] for e in ex], dtype=float))
    return out


def pair(a: dict, b: dict) -> dict:
    """{benchmark: per-question score differences b - a}, questions matched by id, for the benchmarks both have."""
    diffs = {}
    for t in [t for t in BENCHMARKS if t in a and t in b]:
        ids_a, s_a = a[t]
        ids_b, s_b = b[t]
        assert sorted(ids_a) == sorted(ids_b), f"{t}: different question sets"
        pos = {q: i for i, q in enumerate(ids_a)}
        diffs[t] = s_b - s_a[[pos[q] for q in ids_b]]
    return diffs


def bootstrap(diffs: dict, rng) -> dict:
    """{benchmark, 'math4' and 'mean' (when all their benchmarks are in diffs): (difference, 2.5%, 97.5%)} in accuracy points."""
    boots = {t: d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1) for t, d in diffs.items()}
    point = {t: d.mean() for t, d in diffs.items()}
    for name, group in (("math4", MATH4), ("mean", BENCHMARKS)):
        if all(t in diffs for t in group):
            boots[name] = sum(boots[t] for t in group) / len(group)
            point[name] = sum(point[t] for t in group) / len(group)
    return {t: (100 * point[t], *(100 * np.percentile(boots[t], [2.5, 97.5]))) for t in boots}


def fmt(v):
    if v is None:
        return "-"
    d, lo, hi = v
    star = "**" if lo > 0 or hi < 0 else ""
    return f"{star}{d:+.1f}{star} [{lo:+.1f}, {hi:+.1f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("init", help="SFT step the runs started from")
    p.add_argument("--stages", nargs="+", default=["grpo", "opd"], help="run stages to compare with the SFT checkpoint")
    p.add_argument("--sft-name", help="eval_results/ name of the SFT checkpoint (default <model>-sft-step<init>)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    stages = args.stages
    out = args.out or ROOT / "eval_analysis" / '_vs_'.join(stages) / f"{args.model}-sft{args.init}_{'_vs_'.join(stages)}_bootstrap.md"
    res_dir = ROOT / "eval_results"
    sft = question_scores(str(res_dir / (args.sft_name or f"{args.model}-sft-step{args.init}")))
    runs = {}
    for stage in stages:
        runs[stage] = {}
        for d in glob.glob(str(res_dir / f"{args.model}-sft{args.init}-{stage}-step*")):
            try:
                runs[stage][int(re.search(r"-step(\d+)$", d).group(1))] = question_scores(d)
            except (KeyError, IndexError) as e:
                print(f"skipping {d}: incomplete ({e!r})", file=sys.stderr)
    rng = np.random.default_rng(0)
    header = "| | " + " | ".join(COLUMNS) + " |\n|---|" + "---|" * len(COLUMNS) + "\n"
    row = lambda label, r: f"| {label} | " + " | ".join(fmt(r.get(t)) for t in COLUMNS) + " |\n"
    lines = [
        f"# {args.model}: paired bootstrap of eval differences (from SFT step {args.init})\n",
        f"Accuracy points, difference [95% interval], {N_BOOT:,} question resamples (scripts/eval_paired_bootstrap.py). "
        "**Bold**: the interval excludes 0. LiveCodeBenchv5 uses its last repeat only.\n",
    ]
    for stage in stages:
        lines.append(f"\n## {stage} step N - SFT step {args.init}\n\n" + header)
        for step in sorted(runs[stage]):
            lines.append(row(f"step {step}", bootstrap(pair(sft, runs[stage][step]), rng)))
    if len(stages) == 2:
        a, b = stages
        lines.append(f"\n## {b} step N - {a} step N\n\n" + header)
        for step in sorted(set(runs[a]) & set(runs[b])):
            lines.append(row(f"step {step}", bootstrap(pair(runs[a][step], runs[b][step]), rng)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(lines))
    print("".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
