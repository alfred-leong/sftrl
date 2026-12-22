"""
Build the DAPO-Math-17k GRPO training set from open-r1/DAPO-Math-17k-Processed (data/DAPO-Math-17k,
`scripts/download.py dapo17k`): the English subset (14,116 deduplicated AoPS competition
problems, every answer an integer) minus the rows that overlap the eval sets.

Prompts are the plain `prompt` field (the problem, without DAPO's "Answer: $Answer" instructions)
plus the " Write your answer in \\boxed{} format." suffix the other GRPO sets use, so the reward
(scripts/deepmath_reward.py) and the prompt format match the DeepMath runs.

Cleaning: the source mangled backslash escapes into control characters. "\\x0crac{" (604 rows) is
"\\frac{" with its "\\f" read as a form feed and is restored; the remaining form feeds and
vertical tabs (~40) are stray and removed.

Decontamination: DAPO rewrites most problems into "can be expressed as m/n ... relatively prime
... find m+n", so the 13-gram check of scripts/build_deepmath_data.py flags ~600 rows on stock
phrasing alone. Instead, a row is dropped when it holds >= COVERAGE_MIN of some AIME24, AIME25,
AMC23 or MATH500 question's 8-grams (words after removing LaTeX command names, so "\\text{lcm}"
and "{lcm}" match). At 0.25 this drops verbatim copies (25 of AMC23's 40 questions appear word
for word) and reworded or renumbered variants; AIME24 and AIME25 have no real overlap.

Output (verl RL format, shuffled with seed 0): data/dapo17k/grpo_dapo17k.parquet
  prompt       [{"role": "user", "content": problem + MATH_SUFFIX}]
  reward_model {"style": "rule", "ground_truth": integer answer}
  extra_info   index (row in this file), source_index (DAPO's extra_info.index)
and data/dapo17k/grpo_dapo17k_summary.json.

    python scripts/build_dapo17k_data.py
"""

import collections
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/DAPO-Math-17k/en/train-00000-of-00001.parquet"
OUT = ROOT / "data/dapo17k/grpo_dapo17k.parquet"
SEED = 0
EVAL_DIR = ROOT / "third_party/evalchemy/eval/chat_benchmarks"
EVAL_FILES = {
    "AIME24": ("AIME24/data/aime24.json", "problem"),
    "AIME25": ("AIME25/data/aime25.json", "problem"),
    "AMC23": ("AMC23/data/amc23.json", "question"),
    "MATH500": ("MATH500/data/math500.jsonl", "problem"),
}
MATH_SUFFIX = " Write your answer in \\boxed{} format."
NGRAM = 8
COVERAGE_MIN = 0.25


def clean(text: str) -> str:
    text = text.replace("\x0crac{", "\\frac{")
    return text.replace("\x0c", "").replace("\x0b", "")


def ngrams(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", re.sub(r"\\[a-zA-Z]+", " ", text).lower())
    return {" ".join(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def main():
    df = pd.read_parquet(SRC)
    problems = [clean(p) for p in df["prompt"]]
    answers = [r["ground_truth"].strip() for r in df["reward_model"]]
    assert all(re.fullmatch(r"-?\d+", a) for a in answers), "expected integer answers"
    print(f"{len(df)} DAPO-Math-17k (en) rows")

    index = collections.defaultdict(set)  # 8-gram -> training rows holding it
    for i, p in enumerate(problems):
        for g in ngrams(p):
            index[g].add(i)
    drop = {}  # training row -> (eval set, coverage)
    for name, (path, key) in EVAL_FILES.items():
        lines = (EVAL_DIR / path).read_text().splitlines()
        for line in filter(None, map(str.strip, lines)):
            grams = ngrams(json.loads(line)[key])
            hits = collections.Counter(i for g in grams for i in index.get(g, ()))
            for i, c in hits.items():
                if c / len(grams) >= COVERAGE_MIN and c / len(grams) > drop.get(i, ("", 0))[1]:
                    drop[i] = (name, c / len(grams))

    rows = [
        {
            "data_source": "dapo_math_17k",
            "prompt": [{"role": "user", "content": p + MATH_SUFFIX}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": a},
            "extra_info": {"source_index": src["index"]},
        }
        for i, (p, a, src) in enumerate(zip(problems, answers, df["extra_info"]))
        if i not in drop
    ]
    kept = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    kept["extra_info"] = [{**e, "index": i} for i, e in enumerate(kept["extra_info"])]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(OUT, index=False)
    summary = {
        "source_rows": len(df),
        "kept": len(kept),
        "dropped_eval_overlap": dict(collections.Counter(name for name, _ in drop.values())),
        "overlap_rule": f">= {COVERAGE_MIN} of an eval question's {NGRAM}-grams in one row",
        "fixed_frac_escapes": sum("\x0crac{" in p for p in df["prompt"]),
    }
    (OUT.parent / "grpo_dapo17k_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
