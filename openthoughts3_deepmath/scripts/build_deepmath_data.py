"""
Build the DeepMath GRPO training set from DeepMath-103K (data/DeepMath-103K, zwhe99/DeepMath-103K).

Every DeepMath row has a verified final answer (three R1 solutions and the source agree), so
all rows are kept except those that overlap the eval sets: any question sharing a 13-gram of
normalized words with an AIME24, AIME25, AMC23 or MATH500 question is dropped. DeepMath was
decontaminated by its authors with embeddings + an LLM judge; this is a cheap second check
against the exact copies evalchemy uses. It is strict on purpose: most of the 273 rows it drops
only share stock phrasing ("where m and n are relatively prime positive integers"), but a few
are MATH500 test problems reworded (e.g. the reflected parabola, the hot-air balloon), and
dropping 0.3% of the data costs nothing.

Output (verl RL format): data/deepmath/grpo_deepmath.parquet (all kept rows) and
data/deepmath/grpo_deepmath_20k.parquet (SUBSET_SIZE rows, stratified by difficulty: each
difficulty level keeps its share of the full set, largest-remainder rounding, seed 0)
  prompt       [{"role": "user", "content": question + MATH_SUFFIX}]
  reward_model {"style": "rule", "ground_truth": final_answer}
  extra_info   difficulty, topic, index

The prompt suffix is the one scripts/build_grpo_data.py uses, so the two GRPO runs differ in
their questions, not their prompt format.

    python scripts/build_deepmath_data.py
"""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/DeepMath-103K/data"
OUT = ROOT / "data/deepmath/grpo_deepmath.parquet"
OUT_SUBSET = ROOT / "data/deepmath/grpo_deepmath_20k.parquet"
SUBSET_SIZE = 20_000
SEED = 0
EVAL_DIR = ROOT / "third_party/evalchemy/eval/chat_benchmarks"
EVAL_FILES = {
    "AIME24": ("AIME24/data/aime24.json", "problem"),
    "AIME25": ("AIME25/data/aime25.json", "problem"),
    "AMC23": ("AMC23/data/amc23.json", "question"),
    "MATH500": ("MATH500/data/math500.jsonl", "problem"),
}
MATH_SUFFIX = " Write your answer in \\boxed{} format."
NGRAM = 13


def ngrams(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def stratified_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """n rows of df with each difficulty level in proportion to its share of df."""
    difficulty = df["extra_info"].map(lambda e: e["difficulty"])
    counts = difficulty.value_counts().sort_index()
    quota = counts * n / len(df)
    take = quota.astype(int)
    # Give the rows lost to rounding down to the levels with the largest remainders.
    take[(quota - take).sort_values(ascending=False).index[: n - take.sum()]] += 1
    parts = [df[difficulty == level].sample(k, random_state=SEED) for level, k in take.items()]
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    df = pd.concat(pd.read_parquet(f) for f in sorted(SRC.glob("train-*.parquet")))
    print(f"{len(df)} DeepMath-103K rows")

    eval_grams = {}
    for name, (path, key) in EVAL_FILES.items():
        lines = (EVAL_DIR / path).read_text().splitlines()
        for line in filter(None, map(str.strip, lines)):
            for g in ngrams(json.loads(line)[key]):
                eval_grams.setdefault(g, name)

    rows, overlap = [], {name: 0 for name in EVAL_FILES}
    for q, a, diff, topic in zip(df["question"], df["final_answer"], df["difficulty"], df["topic"]):
        hit = min((eval_grams[g] for g in ngrams(q) if g in eval_grams), default=None)
        if hit:
            overlap[hit] += 1
            continue
        rows.append(
            {
                "data_source": "deepmath_103k",
                "prompt": [{"role": "user", "content": q + MATH_SUFFIX}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": a.strip()},
                "extra_info": {"difficulty": float(diff), "topic": topic, "index": len(rows)},
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    kept = pd.DataFrame(rows)
    kept.to_parquet(OUT, index=False)
    subset = stratified_sample(kept, SUBSET_SIZE)
    subset.to_parquet(OUT_SUBSET, index=False)
    level = lambda d: d["extra_info"].map(lambda e: e["difficulty"]).value_counts().sort_index()
    summary = {
        "deepmath_rows": len(df),
        "kept": len(rows),
        f"dropped_{NGRAM}gram_overlap": overlap,
        "subset_rows": len(subset),
        "difficulty_counts": {str(k): {"kept": int(v), "subset": int(level(subset).get(k, 0))} for k, v in level(kept).items()},
    }
    (OUT.parent / "grpo_deepmath_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
