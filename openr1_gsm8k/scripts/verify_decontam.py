"""Independent check that the BUILT RL dataset contains no held-out benchmark problem.

Deliberately not sharing code paths with scripts/check_contamination.py beyond the
normalizer: that script decides what to block, this one audits the artifact that
actually reaches GRPO. It is exhaustive (every benchmark problem against every RL
prompt), which is how the first blocklist was caught leaving 7 duplicates behind.

Exits non-zero on any residual overlap, so it can gate a pipeline.

    python scripts/verify_decontam.py [--jaccard 0.8]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from datasets import load_dataset, load_from_disk  # noqa: E402

from sft2rl.text_norm import jaccard, norm_problem, problem_tokens  # noqa: E402

RL_DIR = "/external2/alfred/sft2rl-transition-signal/rl_data-openr1"
BENCHMARKS = [
    ("math500", "HuggingFaceH4/MATH-500", "test", "problem"),
    ("minerva", "math-ai/minervamath", "test", "question"),
    ("aime2024", "Maxwell-Jia/AIME_2024", "train", "Problem"),
    ("aime2025", "math-ai/aime25", "test", "problem"),
    ("amc23", "math-ai/amc23", "test", "question"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--rl_dir", default=RL_DIR)
    args = ap.parse_args()
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    open("/tmp/empty_hf_token", "w").close()
    os.environ["HF_TOKEN_PATH"] = "/tmp/empty_hf_token"

    prompts = []
    for split in ("train", "val"):
        for r in load_from_disk(os.path.join(args.rl_dir, split)):
            prompts.append(next(m["content"] for m in r["prompt"] if m["role"] == "user"))
    print(f"RL set (train+val): {len(prompts):,} prompts from {args.rl_dir}")

    rl_norm = {norm_problem(p) for p in prompts}
    rl_tok = [problem_tokens(p) for p in prompts]

    leaks = 0
    print(f"{'benchmark':10s} {'n':>4s}  exact  near(j>={args.jaccard})")
    for label, hf_id, split, field in BENCHMARKS:
        ds = load_dataset(hf_id, "default", split=split)
        n_exact = n_near = 0
        for p in ds[field]:
            if norm_problem(p) in rl_norm:
                n_exact += 1
                continue
            pt = problem_tokens(p)
            if any(jaccard(pt, t) >= args.jaccard for t in rl_tok):
                n_near += 1
        leaks += n_exact + n_near
        flag = "  <-- LEAK" if (n_exact + n_near) else ""
        print(f"{label:10s} {len(ds):4d}  {n_exact:5d}  {n_near:5d}{flag}")

    if leaks:
        raise SystemExit(f"\nFAIL: {leaks} benchmark problems still present in RL training data")
    print("\nPASS: all five benchmarks are disjoint from the RL training set")


if __name__ == "__main__":
    main()
