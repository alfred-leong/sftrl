"""
Copy eval.sh's results files without the model outputs, so the scores can be committed.

evalchemy's results_*.json store every prompt and generation under results.<task>.examples
(50-90 MB per file); eval_results/ itself is gitignored. This writes each
eval_results/<name>/<run>/results_*.json to eval_results_summary/<name>/<run>/ with the
examples dropped and everything else kept: accuracy, std err, per-repeat run_stats, the eval
config, model name, chat template and timing (a few KB per file). eval_results/archive/ (superseded
runs) is skipped. Existing summaries are rewritten, so rerun it after new evals finish.

    python scripts/slim_eval_results.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "eval_results"
DST = ROOT / "eval_results_summary"


def main():
    n = 0
    for f in sorted(SRC.glob("*/*/results_*.json")):
        rel = f.relative_to(SRC)
        if rel.parts[0] == "archive":
            continue
        d = json.loads(f.read_text())
        for task in d["results"].values():
            task.pop("examples", None)
        out = DST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(d, indent=1) + "\n")
        n += 1
    print(f"wrote {n} files to {DST.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
