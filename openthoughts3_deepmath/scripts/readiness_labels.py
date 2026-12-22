"""
GRPO-gain labels for scripts/readiness_probe.py analyze: for each SFT start with an evaluated
grpo_deepmath_dapo run, math4 (mean of AIME24, AIME25, AMC23, MATH500 accuracy, in points) of the
GRPO checkpoint minus math4 of the SFT start.

    python scripts/readiness_labels.py [--model Qwen3-4B-Base] [--stage grpo_deepmath_dapo] [--out probes/readiness/labels.json]

The SFT start's math4 averages every evalchemy run of it found (eval_results_summary/ and
eval_results/, e.g. <model>-sft-step<N> and <model>-sft-step<N>-local), since reruns of one
checkpoint differ by a few points. Two labels per start:
  gain_step100     GRPO step 100 - SFT
  gain_mean50_100  mean of GRPO steps 50, 75, 100 - SFT (less noisy)
Writes {"<label>": {"sft<N>" | "base": gain}} to --out and prints the table.
"""

import argparse
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATH4 = ["AIME24", "AIME25", "AMC23", "MATH500"]


def math4(dirname):
    """math4 of each evalchemy run under eval_results*/<dirname>/ (latest result per benchmark per root)."""
    runs = []
    for root in ["eval_results_summary", "eval_results"]:
        acc = {}
        for f in sorted(glob.glob(str(ROOT / root / dirname / "**/results_*.json"), recursive=True)):
            try:
                res = json.load(open(f))["results"]
            except (json.JSONDecodeError, KeyError):
                continue
            for t in MATH4:
                if t in res:
                    acc[t] = 100 * res[t].get("accuracy_avg", res[t].get("accuracy"))
        if len(acc) == 4:
            runs.append(sum(acc.values()) / 4)
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen3-4B-Base")
    p.add_argument("--stage", default="grpo_deepmath_dapo")
    p.add_argument("--out", default=str(ROOT / "probes/readiness/labels.json"))
    args = p.parse_args()
    starts = set()
    for root in ["eval_results_summary", "eval_results"]:
        for d in (ROOT / root).glob(f"{args.model}-*-{args.stage}-step*"):
            m = re.fullmatch(rf"{re.escape(args.model)}-(sft\d+|base)-{re.escape(args.stage)}-step\d+", d.name)
            if m:
                starts.add(m.group(1))
    labels = {"gain_step100": {}, "gain_mean50_100": {}}
    print(f"{'start':8s} {'SFT math4 (runs)':28s} {'s25':>6s} {'s50':>6s} {'s75':>6s} {'s100':>6s} {'gain100':>8s} {'gain50-100':>10s}")
    for s in sorted(starts, key=lambda s: -1 if s == "base" else int(s[3:])):
        sft_dir = args.model if s == "base" else f"{args.model}-sft-step{s[3:]}"
        sft_runs = math4(sft_dir) + math4(sft_dir + "-local")
        rl = {n: math4(f"{args.model}-{s}-{args.stage}-step{n}") for n in (25, 50, 75, 100)}
        rl = {n: sum(v) / len(v) for n, v in rl.items() if v}
        if not sft_runs or 100 not in rl:
            print(f"{s:8s} skipped: SFT runs {sft_runs}, GRPO steps {sorted(rl)}")
            continue
        base = sum(sft_runs) / len(sft_runs)
        labels["gain_step100"][s] = round(rl[100] - base, 2)
        if all(n in rl for n in (50, 75, 100)):
            labels["gain_mean50_100"][s] = round((rl[50] + rl[75] + rl[100]) / 3 - base, 2)
        cells = " ".join(f"{rl[n]:6.1f}" if n in rl else f"{'-':>6s}" for n in (25, 50, 75, 100))
        runs = ", ".join(f"{x:.1f}" for x in sft_runs)
        print(f"{s:8s} {base:5.1f} ({runs}){'':{max(0, 20 - len(runs))}s} {cells} {labels['gain_step100'][s]:+8.1f} {labels['gain_mean50_100'].get(s, float('nan')):+10.1f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(labels, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
