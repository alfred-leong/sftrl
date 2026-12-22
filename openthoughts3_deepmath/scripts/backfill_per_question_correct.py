"""
Add results.<task>.per_question_correct (per question, per repeat: solved or not; what pass@k
needs) to eval.sh results files written before evalchemy saved it. Rescored from the saved
model answers with evalchemy's own checks, for AIME24, AIME25, AMC23 and GPQADiamond; each
repeat's count must equal the file's run_stats, or the file is left alone. LiveCodeBenchv5 kept
only its last repeat's results, so it has to be re-evaluated; MATH500 has one sample (pass@1 is
its accuracy).

    $EVALCHEMY_ENV/bin/python scripts/backfill_per_question_correct.py [eval_results/<name> ...]

Default: every eval_results/*/ folder. Then run scripts/slim_eval_results.py to copy the field
into eval_results_summary/.
"""

import json
import sys
from pathlib import Path

from lm_eval.tasks.hendrycks_math.utils import is_equiv

ROOT = Path(__file__).resolve().parent.parent
CHECKS = {
    "AIME24": lambda e, i: is_equiv(str(e["expected_answer"]), str(e["model_answers"][i])),
    "AIME25": lambda e, i: is_equiv(str(e["answer"]), e["model_answers"][i]),
    "AMC23": lambda e, i: is_equiv(str(e["answer"]), e["model_answers"][i]),
    "GPQADiamond": lambda e, i: e["answer"] == e["model_answers"][i],
}


def main():
    dirs = [Path(a).resolve() for a in sys.argv[1:]] or sorted((ROOT / "eval_results").glob("*/"))
    for d in dirs:
        for f in sorted(d.glob("*/results_*.json")):
            data = json.loads(f.read_text())
            changed = []
            for task, check in CHECKS.items():
                r = data["results"].get(task)
                if not r or "examples" not in r or "per_question_correct" in r:
                    continue
                pqc = [[bool(check(e, i)) for i in range(r["num_repeat"])] for e in r["examples"]]
                counts = [sum(q[i] for q in pqc) for i in range(r["num_repeat"])]
                if counts != [s["num_solved"] for s in r["run_stats"]]:
                    print(f"  {f.relative_to(ROOT)} {task}: rescored {counts} != run_stats, skipped")
                    continue
                r["per_question_correct"] = pqc
                changed.append(task)
            if changed:
                f.write_text(json.dumps(data, indent=2, ensure_ascii=False))
                print(f"{f.relative_to(ROOT)}: {', '.join(changed)}")


if __name__ == "__main__":
    main()
