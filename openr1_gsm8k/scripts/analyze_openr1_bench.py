"""Assemble the Study E held-out benchmark matrix (label x task) from lm-eval outputs.

Written fresh rather than adapted from run_math_phase5.sh's inline printer, which had an
aggregation bug that emitted all em-dashes while the underlying results*.json were fine.
This one resolves each metric key EXPLICITLY per task and says so in the output, so a
wrong key shows up as a loud KEY? rather than a silent blank.

    python scripts/analyze_openr1_bench.py [--outroot .../eval/downstream-openr1]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

ROOT = "/external2/alfred/sft2rl-transition-signal"
OUTROOT = os.path.join(ROOT, "eval", "downstream-openr1")

# task -> the filter-qualified metric key lm-eval actually writes. The avg@8 tasks
# declare `filter_list: [{name: avg8, ...}]`, so their key is `exact_match,avg8`; the
# greedy tasks fall back to the default filter, whose name is `none`.
TASK_KEYS = {
    "openr1_math500": "exact_match,none",
    "openr1_minerva": "exact_match,none",
    "openr1_aime2024": "exact_match,avg8",
    "openr1_aime2025": "exact_match,avg8",
    "openr1_amc23": "exact_match,avg8",
}
PRETTY = {
    "openr1_math500": "MATH-500",
    "openr1_minerva": "Minerva",
    "openr1_aime2024": "AIME-24",
    "openr1_aime2025": "AIME-25",
    "openr1_amc23": "AMC-23",
}
PROTOCOL = {
    "openr1_math500": "greedy",
    "openr1_minerva": "greedy",
    "openr1_aime2024": "avg@8",
    "openr1_aime2025": "avg@8",
    "openr1_amc23": "avg@8",
}


def find_results(label_dir: str):
    """Newest results*.json under a label dir (lm-eval nests one level per model path)."""
    cands = glob.glob(os.path.join(label_dir, "**", "results*.json"), recursive=True)
    if not cands:
        return None
    with open(max(cands, key=os.path.getmtime)) as f:
        return json.load(f)


def metric_for(res: dict, task: str):
    """Return (value, stderr, note). note is non-empty when the expected key was absent."""
    r = (res.get("results") or {}).get(task)
    if r is None:
        return None, None, "no-task"
    key = TASK_KEYS[task]
    if key in r:
        se = r.get(key.replace("exact_match", "exact_match_stderr"))
        return r[key], se, ""
    # Loud fallback: report what WAS there so a key change is visible, not swallowed.
    alt = [k for k in r if k.startswith("exact_match") and not k.endswith("stderr")]
    if alt:
        return r[alt[0]], None, f"KEY? used {alt[0]} (expected {key})"
    return None, None, f"KEY? none of {sorted(r)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outroot", default=OUTROOT)
    args = ap.parse_args()

    labels = sorted(
        d for d in os.listdir(args.outroot)
        if os.path.isdir(os.path.join(args.outroot, d)) and d not in ("compare",))
    if not labels:
        raise SystemExit(f"no label dirs under {args.outroot}")

    tasks = list(TASK_KEYS)
    rows, out, notes = [], {}, []
    hdr = f"{'model':>18s} " + " ".join(f"{PRETTY[t]:>9s}" for t in tasks)
    rows += [f"=== Study E — held-out math ({args.outroot}) ===", "",
             f"{'':>18s} " + " ".join(f"{PROTOCOL[t]:>9s}" for t in tasks), hdr,
             "-" * len(hdr)]
    for label in labels:
        res = find_results(os.path.join(args.outroot, label))
        if res is None:
            rows.append(f"{label:>18s} " + " ".join(f"{'—':>9s}" for _ in tasks))
            continue
        cells, out[label] = [], {}
        for t in tasks:
            v, se, note = metric_for(res, t)
            if note:
                notes.append(f"{label}/{t}: {note}")
            cells.append(f"{v:9.3f}" if v is not None else f"{'—':>9s}")
            if v is not None:
                out[label][t] = {"value": v, "stderr": se, "protocol": PROTOCOL[t],
                                 "metric_key": TASK_KEYS[t]}
        rows.append(f"{label:>18s} " + " ".join(cells))

    rows += ["",
             "greedy = single sample, do_sample=false (MATH-500 n=500, Minerva n=272)",
             "avg@8  = mean over 8 samples @ temp 0.6 / top_p 0.95 (AIME n=30 each, AMC n=40);",
             "         all 8 reach the scorer via the tasks' take_first_k filter",
             "All five sets are disjoint from the RL training data — see",
             "eval/openr1/contamination.json and scripts/verify_decontam.py."]
    if notes:
        rows += ["", "!! METRIC KEY WARNINGS (do not trust these cells):"] + \
                [f"   {n}" for n in notes]

    text = "\n".join(rows)
    print(text)
    with open(os.path.join(args.outroot, "summary.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(args.outroot, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWROTE {args.outroot}/summary.{{txt,json}}")


if __name__ == "__main__":
    main()
