"""Re-score the Study E avg@8 tasks from saved samples and patch results*.json in place.

Why this exists: the first run of the Phase-6 sweep scored every avg@8 task as exactly
0.0. hardmath_utils._make_avgk received lm-eval's filtered results in their nested form
(results == [[gen1..gen8]] when a take_first_k filter is declared), passed the inner LIST
to math_verify.parse, and the try/except turned every doc into a silent zero. The
generations themselves were saved by --log_samples, so no GPU time is needed to fix the
numbers: this script re-runs the (fixed) scorer over samples_<task>_*.jsonl and rewrites
`exact_match,avg8` / `exact_match_stderr,avg8` in the matching results*.json.

Idempotent and self-verifying: if the stored value already matches the recomputed one
(a run that started after the scorer fix), it is reported as VERIFIED and left alone;
otherwise the original value is preserved under `_rescored` provenance in the file.

    python scripts/rescore_openr1_avg8.py [--outroot .../eval/downstream-openr1] [--dry]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "configs", "lm_eval", "tasks"))
import hardmath_utils  # noqa: E402  (the FIXED scorer)

ROOT = "/external2/alfred/sft2rl-transition-signal"
TASK_FN = {
    "openr1_amc23": hardmath_utils.process_answer_avgk,
    "openr1_aime2024": hardmath_utils.process_Answer_avgk,
    "openr1_aime2025": hardmath_utils.process_answer_avgk,
}


def rescore_task(samples_path: str, fn) -> tuple[float, float, int]:
    scores = []
    with open(samples_path) as f:
        for line in f:
            d = json.loads(line)
            scores.append(fn(d["doc"], d["filtered_resps"])["exact_match"])
    n = len(scores)
    mean = sum(scores) / n
    se = statistics.stdev(scores) / n**0.5 if n > 1 else 0.0
    return mean, se, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outroot", default=os.path.join(ROOT, "eval", "downstream-openr1"))
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    for label in sorted(os.listdir(args.outroot)):
        label_dir = os.path.join(args.outroot, label)
        if not os.path.isdir(label_dir):
            continue
        res_files = glob.glob(os.path.join(label_dir, "**", "results*.json"), recursive=True)
        if not res_files:
            print(f"{label}: no results*.json (still running?) -> skip")
            continue
        res_path = max(res_files, key=os.path.getmtime)
        with open(res_path) as f:
            res = json.load(f)
        changed = False
        for task, fn in TASK_FN.items():
            r = (res.get("results") or {}).get(task)
            if r is None:
                continue
            samp = sorted(glob.glob(os.path.join(
                os.path.dirname(res_path), f"samples_{task}_*.jsonl")))
            if not samp:
                print(f"{label}/{task}: no samples file -> cannot rescore")
                continue
            mean, se, n = rescore_task(samp[-1], fn)
            old = r.get("exact_match,avg8")
            if old is not None and abs(old - mean) < 1e-9:
                print(f"{label}/{task}: VERIFIED {mean:.4f} (n={n})")
                continue
            print(f"{label}/{task}: PATCH {old} -> {mean:.4f} ±{se:.4f} (n={n})")
            r.setdefault("_rescored", {})[task] = {
                "original_exact_match,avg8": old,
                "reason": "nested filtered_resps scored 0.0 by pre-fix _make_avgk",
                "rescored_from": os.path.basename(samp[-1]),
            }
            r["exact_match,avg8"] = mean
            r["exact_match_stderr,avg8"] = se
            changed = True
        if changed and not args.dry:
            with open(res_path, "w") as f:
                json.dump(res, f, indent=1)
            print(f"{label}: wrote {os.path.relpath(res_path, args.outroot)}")


if __name__ == "__main__":
    main()
