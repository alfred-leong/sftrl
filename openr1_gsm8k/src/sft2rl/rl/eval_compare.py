"""Compare lm-eval results between two runs (e.g. SFT baseline vs post-GRPO).

    python -m sft2rl.rl.eval_compare \
        --baseline /external2/.../runs_rl/rl-seed1/lm_eval/baseline \
        --rl       /external2/.../runs_rl/rl-seed1/lm_eval/rl \
        --out      /external2/.../runs_rl/rl-seed1/lm_eval/comparison.json

Reads each run's lm-eval results JSON, extracts the primary metric per task, and
writes a side-by-side comparison with deltas.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

# Metric to report per task (lm-eval keys are "<metric>,<filter>"; we pick a primary).
# Keys are filter-specific: gsm8k -> exact_match,flexible-extract; humaneval(_instruct)
# -> pass@1,create_test; ifeval -> inst_level_strict_acc,none; truthfulqa_mc2 -> acc,none.
# Each task only carries its own keys, so this cross-task order is unambiguous.
_PREFERRED = ["exact_match,flexible-extract",   # gsm8k (chat: extract last number)
              "pass@1,create_test",             # humaneval / humaneval_instruct
              "inst_level_strict_acc,none",     # ifeval
              "acc,none",                        # truthfulqa_mc2 (mc2 acc)
              "exact_match,strict-match", "exact_match,none", "acc_norm,none",
              "pass@1,none", "prompt_level_strict_acc,none", "score,none", "mc2,none"]


def _find_results_json(path: str) -> str:
    if os.path.isfile(path):
        return path
    # lm-eval writes <out>/<model_sanitized>/results_<ts>.json (and sometimes results.json)
    cands = glob.glob(os.path.join(path, "**", "results*.json"), recursive=True)
    if not cands:
        raise FileNotFoundError(f"no results*.json under {path}")
    return max(cands, key=os.path.getmtime)


def _primary_metric(task_metrics: dict) -> tuple[str, float] | None:
    for key in _PREFERRED:
        if key in task_metrics and isinstance(task_metrics[key], (int, float)):
            return key, float(task_metrics[key])
    # fallback: first float-valued metric that isn't a stderr
    for k, v in task_metrics.items():
        if isinstance(v, (int, float)) and "stderr" not in k and k != "alias":
            return k, float(v)
    return None


def _load(path: str) -> dict:
    with open(_find_results_json(path)) as f:
        return json.load(f).get("results", {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--rl", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base, rl = _load(args.baseline), _load(args.rl)
    tasks = sorted(set(base) | set(rl))
    rows, table = {}, []
    for t in tasks:
        bm = _primary_metric(base.get(t, {})) if t in base else None
        rm = _primary_metric(rl.get(t, {})) if t in rl else None
        b = bm[1] if bm else None
        r = rm[1] if rm else None
        delta = (r - b) if (b is not None and r is not None) else None
        metric = (bm or rm or ("?", None))[0]
        rows[t] = {"metric": metric, "baseline": b, "rl": r, "delta": delta}
        table.append(f"  {t:32s} {metric:18s} "
                     f"base={_fmt(b)} rl={_fmt(r)} Δ={_fmt(delta)}")

    with open(args.out, "w") as f:
        json.dump({"baseline_dir": args.baseline, "rl_dir": args.rl,
                   "tasks": rows}, f, indent=2)
    print("=== lm-eval: SFT baseline vs post-GRPO ===")
    print("\n".join(table))
    print(f"\nwrote {args.out}")


def _fmt(x):
    return f"{x:.4f}" if isinstance(x, float) else "  -  "


if __name__ == "__main__":
    main()
