#!/usr/bin/env python
"""Turn SFT-data-64 into a probe set with the same shape as RL-data-64.

    PYTHONPATH=src python scripts/math_gsm/build_sft_probe_set.py

SFT-data-64 ships full conversations (`messages` = system/user/assistant); the probe
wants `prompt` (the messages BEFORE the assistant turn) plus a gold `answer`. The gold
is taken from the reference assistant turn with the same extractor the scorer uses, so
grading is identical on both probe sets.

The two sets share their system message and have ZERO overlapping user prompts, so this
is a genuinely disjoint second corpus, not a re-slice of the first.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from sft2rl.rl.rewards.math_reward import _gsm8k_extract

G = Path("/home/daohieu/maplecg_nfs_public/alfred/sft2rl-transition-signal/math-gsm")
SRC = G / "data/SFT-data-64.jsonl"
OUT = G / "data/SFT-probe-64.jsonl"


def main() -> None:
    rows, dropped = [], 0
    for line in SRC.open():
        r = json.loads(line)
        msgs = r["messages"]
        if msgs[-1]["role"] != "assistant":
            dropped += 1; continue
        gold = _gsm8k_extract(msgs[-1]["content"])
        if gold is None:
            dropped += 1; continue
        rows.append({"prompt": msgs[:-1], "answer": gold, "source": r["source"],
                     "reference": msgs[-1]["content"]})
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {OUT}  ({len(rows)} rows, {dropped} dropped)")
    print(f"  source field: {rows[0]['source']}")
    print(f"  prompt roles: {[m['role'] for m in rows[0]['prompt']]}")
    print(f"  first 5 golds: {[r['answer'] for r in rows[:5]]}")


if __name__ == "__main__":
    main()
