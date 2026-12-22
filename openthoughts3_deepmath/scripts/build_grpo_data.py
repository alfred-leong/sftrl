"""
Build the GRPO training set: the math rows of data/rl_or_opd, with reference answers.

OpenThoughts3's math questions come from OpenMathInstruct-2 (source ai2-adapt-dev/openmath-2-math)
and carry no answer. The reference answer is OpenMathInstruct-2's `expected_answer`, matched on
the exact (stripped) problem text. For augmented problems that answer is itself a majority vote
of Llama-3.1-405B solutions, so it is not a verified label. Code and science rows stay in
rl_or_opd for OPD; they have no verifiable answer.

Output (verl RL format): data/rl_or_opd/grpo_math.parquet
  prompt       [{"role": "user", "content": question + MATH_SUFFIX}]
  reward_model {"style": "rule", "ground_truth": expected_answer}

The suffix is tinker-cookbook's MathEnv question suffix (recipes/math_rl/math_env.py), the
environment whose reward scripts/cookbook_math_reward.py reproduces.

    python scripts/build_grpo_data.py
"""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RL = ROOT / "data/rl_or_opd/rl_or_opd.parquet"
OMI2 = ROOT / "data/OpenMathInstruct-2/data"
OUT = ROOT / "data/rl_or_opd/grpo_math.parquet"
MATH_SOURCE = "ai2-adapt-dev/openmath-2-math"
MATH_SUFFIX = " Write your answer in \\boxed{} format."


def main():
    rl = pq.read_table(RL, columns=["domain", "source", "question_id", "ot3_index", "conversations"])
    rl = rl.filter(pc.equal(rl.column("source"), MATH_SOURCE))
    questions = pc.struct_field(pc.list_element(rl.column("conversations"), 0), "value").to_pylist()
    print(f"{len(questions)} math questions in {RL.name}")

    wanted = {q.strip() for q in questions}
    answers = defaultdict(set)
    for f in sorted(OMI2.glob("train-*.parquet")):
        t = pq.read_table(f, columns=["problem", "expected_answer"])
        for p, a in zip(t.column("problem").to_pylist(), t.column("expected_answer").to_pylist()):
            p = p.strip()
            if p in wanted:
                answers[p].add(a.strip())
        print(f"scanned {f.name}: {len(answers)} matched so far", flush=True)

    rows, unmatched, ambiguous = [], 0, 0
    for q, qid, idx in zip(questions, rl.column("question_id").to_pylist(), rl.column("ot3_index").to_pylist()):
        found = answers.get(q.strip())
        if not found:
            unmatched += 1
            continue
        if len(found) > 1:
            ambiguous += 1
            continue
        rows.append(
            {
                "data_source": "openthoughts3_math",
                "prompt": [{"role": "user", "content": q + MATH_SUFFIX}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": next(iter(found))},
                "extra_info": {"question_id": qid, "ot3_index": idx, "index": len(rows)},
            }
        )
    pd.DataFrame(rows).to_parquet(OUT, index=False)
    summary = {
        "math_questions": len(questions),
        "with_unique_answer": len(rows),
        "no_match_in_openmathinstruct2": unmatched,
        "conflicting_answers": ambiguous,
    }
    (OUT.parent / "grpo_math_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
