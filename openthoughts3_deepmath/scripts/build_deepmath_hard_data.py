"""
Build the DeepMath DAPO training set (scripts/grpo_deepmath_dapo.sh): the harder DeepMath-103K
levels, from data/deepmath/grpo_deepmath.parquet (scripts/build_deepmath_data.py: all of
DeepMath-103K minus the eval-set overlaps).

Keeps every row with difficulty >= MIN_DIFFICULTY (7: 32,383 rows, the hardest 32% of the set),
shuffled with seed 0. The run is 100 steps of 128 prompts, but DAPO group filtering draws more
than 128 prompts a step (each group whose 8 rollouts all score the same is dropped and refilled),
so the set holds every hard row rather than exactly 12,800: about 324 prompts a step before any
prompt is reused. grpo_deepmath_dapo.sh logs the prompts drawn per step
(training/filter_groups/drawn_prompts).

Output: data/deepmath/grpo_deepmath_hard.parquet (same columns as grpo_deepmath.parquet) and
data/deepmath/grpo_deepmath_hard_summary.json (row counts per difficulty).

    python scripts/build_deepmath_hard_data.py
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/deepmath/grpo_deepmath.parquet"
OUT = ROOT / "data/deepmath/grpo_deepmath_hard.parquet"
MIN_DIFFICULTY = 7.0
SEED = 0
STEPS, BATCH = 100, 128


def main():
    df = pd.read_parquet(SRC)
    difficulty = df["extra_info"].map(lambda e: e["difficulty"])
    hard = df[difficulty >= MIN_DIFFICULTY].sample(frac=1, random_state=SEED).reset_index(drop=True)
    assert len(hard) >= STEPS * BATCH, f"{len(hard)} rows < {STEPS} steps x {BATCH} prompts"
    hard.to_parquet(OUT, index=False)
    counts = hard["extra_info"].map(lambda e: e["difficulty"]).value_counts().sort_index()
    summary = {
        "source_rows": len(df),
        "min_difficulty": MIN_DIFFICULTY,
        "rows": len(hard),
        "prompts_per_step_before_reuse": round(len(hard) / STEPS, 1),
        "difficulty_counts": {str(k): int(v) for k, v in counts.items()},
    }
    (OUT.parent / "grpo_deepmath_hard_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
