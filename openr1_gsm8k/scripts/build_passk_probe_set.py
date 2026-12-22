"""Freeze the 100 DAPO prompts that every SFT checkpoint is scored on for pass@100.

The probe set must be IDENTICAL across doses and across batch-size arms, otherwise the
pass@k curves are not comparable -- so this refuses to overwrite an existing set. It
also writes logs/openr1/passk_prompts.json (hashes + problem prefixes) so the selection
is auditable without loading the arrow dataset.

These prompts stay INSIDE the RL training set on purpose: pass@k here measures the
GRPO-addressable signal on prompts RL will actually train on. It is a PRE-RL
measurement, so there is no leakage -- but do not reuse it post-RL as if it were
held out.

    python scripts/build_passk_probe_set.py [--n 100] [--seed 0] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from datasets import load_from_disk  # noqa: E402

RL_DIR = "/external2/alfred/sft2rl-transition-signal/rl_data-openr1"
OUT_DIR = os.path.join(RL_DIR, "passk_probe")
AUDIT = os.path.join(os.path.dirname(__file__), "..", "logs", "openr1", "passk_prompts.json")


def user_turn(row) -> str:
    return next(m["content"] for m in row["prompt"] if m["role"] == "user")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rl_dir", default=RL_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing probe set (BREAKS comparability with "
                         "every pass@k number already measured -- only for a fresh study)")
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.force:
        raise SystemExit(
            f"{args.out} already exists. The probe set is frozen so that every dose and "
            f"every batch-size arm is scored on the same prompts; rebuilding it would "
            f"invalidate the pass@k numbers already collected. Pass --force only if you "
            f"are starting the study over.")

    train = load_from_disk(os.path.join(args.rl_dir, "train"))
    idx = list(range(len(train)))
    random.Random(args.seed).shuffle(idx)
    idx = sorted(idx[:args.n])
    probe = train.select(idx)
    probe.save_to_disk(args.out)

    audit = {
        "source": os.path.join(args.rl_dir, "train"),
        "n_source_rows": len(train),
        "n": len(probe),
        "seed": args.seed,
        "prompts": [
            {"train_idx": i,
             "sha256": hashlib.sha256(user_turn(r).encode()).hexdigest()[:16],
             "answer": r["answer"],
             "problem": user_turn(r)[:200]}
            for i, r in zip(idx, probe)
        ],
    }
    path = os.path.abspath(AUDIT)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(audit, f, indent=2)

    print(f"WROTE {args.out}: {len(probe)} prompts (seed {args.seed}) from {len(train)} rows")
    print(f"WROTE {path}")
    print(f"set fingerprint: "
          f"{hashlib.sha256(''.join(p['sha256'] for p in audit['prompts']).encode()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
