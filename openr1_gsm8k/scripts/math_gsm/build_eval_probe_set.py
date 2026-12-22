#!/usr/bin/env python
"""Turn the three held-out eval benchmarks into one probe set.

    PYTHONPATH=src python scripts/math_gsm/build_eval_probe_set.py

WHY THIS EXISTS. Our other two probe corpora (RL-data-64, SFT-probe-64) are DISJOINT from
the evaluation benchmarks, so pass@k measured on them predicts post-RL across genuinely
held-out problems. Kang et al. appear to evaluate their Pass@64 predictor on the same 7
benchmarks they report post-RL on -- predictor and target sharing problems. This corpus
reproduces that setup on our arm so the two can be compared directly: identical models,
identical k ladder, identical grading, only the prompt set differs.

The prompt is byte-identical to the eval harness: the system turn is the one every
grade_* task supplies via --system_instruction, and the user turn is doc_to_text
("Question: {question}\\nAnswer:") verbatim from eval/tasks/grade_*.yaml.

All 900 rows carry ONE source value ("grade_eval") because probe_learnability filters
rows by a single --source; the per-benchmark origin is kept in `benchmark` so pass@k can
be split three ways afterwards.

NOTE the eval harness itself is GREEDY (generation_kwargs: do_sample=false), so the
post-RL target is greedy pass@1 on these problems while this probe samples at
temperature 1.0. Same problems, different decoding -- that is the paper's setup too
(they sample at t=1.0), but it is not the same quantity as the target.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "sft2rl/math-gsm"
OUT = Path("/home/daohieu/maplecg_nfs_public/daohieu/sft2rl-transition-signal/"
           "math-gsm-17b/data/EVAL-probe-900.jsonl")
FILES = {"gsm8k_test": "eval/data/gsm8k_test300.jsonl",
         "svamp": "eval/data/svamp300.jsonl",
         "multiarith_test": "eval/data/multiarith300.jsonl"}

SYSTEM = ("You are a helpful assistant who is an expert at solving math problems. "
          "Solve the following math problem and return the solution in the following "
          "format:\n\nStep 1: <step 1>\nStep 2: <step 2>\n.\n.\nStep n: <step n>\n\n"
          "#### <Final numerical answer>")


def main() -> None:
    rows = []
    for bench, path in FILES.items():
        p = hf_hub_download(REPO, path)
        for line in Path(p).open():
            r = json.loads(line)
            rows.append({
                "prompt": [{"role": "system", "content": SYSTEM},
                           {"role": "user",
                            "content": f"Question: {r['question']}\nAnswer:"}],
                "answer": str(r["answer"]),
                "source": "grade_eval",
                "benchmark": bench,
                "id": r["id"],
            })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = {}
    for r in rows:
        n[r["benchmark"]] = n.get(r["benchmark"], 0) + 1
    print(f"wrote {OUT}  ({len(rows)} prompts: {n})")


if __name__ == "__main__":
    main()
