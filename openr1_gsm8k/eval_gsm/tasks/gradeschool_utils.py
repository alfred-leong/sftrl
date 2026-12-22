"""Scoring for the grade-school held-out family (grade_gsm8k / grade_svamp /
grade_multiarith).

DIFFERENT FROM hardmath_utils.py ON PURPOSE. That module wraps the gold in \\boxed{} and
hands both sides to math_verify, because the openr1 arms train a policy that answers in
\\boxed{}. This arm's policy is trained (and rewarded) to answer in GSM8K's format:

    Step 1: <step 1>
    ...
    #### <Final numerical answer>

so the metric here is the number after the last `####`, with a numeric fallback --
identical logic to src/sft2rl/rl/rewards/math_reward.py:36-69, which is what scores the
GRPO reward. Keeping the eval metric and the training reward the SAME function is the
point: a policy is not being graded on a convention it was never taught.

Why the code is duplicated rather than imported: lm-eval loads `!function` modules by
path from --include_path, and src/ is not on PYTHONPATH inside the lm_eval process. The
duplication is small and both copies are pinned by tests/test_grade_scorer.py.

All three benchmarks are normalised to one {question, answer} schema by
scripts/build_grade_evalsets.py, so ONE process_results serves all three.
"""
import re

_HASH_RE = re.compile(r"####\s*([^\n]+)")
# A currency symbol may sit BETWEEN the sign and the digits ("-$20", "-£4.50"). A plain
# `-?\d` matches only "20" there and silently drops the sign, so a correct "-20" would
# score ZERO. No whitespace is allowed in the pattern, or "5 - 2 = 3" would parse "- 2"
# and the last-number fallback would invent negatives out of ordinary prose.
# _CURRENCY must stay in sync with what _norm_num strips, or a captured symbol turns a
# parseable answer into None. Mirrors math_reward.py; tests/test_grade_scorer.py pins it.
_CURRENCY = "$£€"
_NUM_RE = re.compile(r"-?[" + _CURRENCY + r"]?\d[\d,]*(?:\.\d+)?")


def _norm_num(s):
    """Normalize a numeric answer string -> float, or None if not numeric."""
    if s is None:
        return None
    s = s.strip().rstrip(".").replace(",", "").replace("%", "").strip()
    for c in _CURRENCY:
        s = s.replace(c, "")
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        return None


def _extract(text):
    """Predicted answer: the number after the last `####`, else the last number anywhere.

    LAST wins deliberately -- identical logic and identical reasoning to
    src/sft2rl/rl/rewards/math_reward.py::_gsm8k_extract (see its docstring): it is
    what makes self-correction ("#### 5 ... wait, recomputing ... #### 27") score
    against the corrected answer, which tests/test_grade_scorer.py pins.

    The fallback (no `####` at all) matters more here than in training. A policy at a low
    SFT dose has not reliably learned the `####` convention yet, and scoring it 0 for
    formatting alone would confound "cannot do arithmetic" with "has not learned the
    trailer" -- exactly the dose effect this study is trying to measure.
    """
    m = _HASH_RE.findall(text)
    if m:
        n = _NUM_RE.search(m[-1])
        if n:
            return n.group(0)
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def _score(gold, text):
    pred = _extract(text)
    g, p = _norm_num(gold), _norm_num(pred)
    if g is None or p is None:
        # Fall back to exact string match on the normalized token.
        return 1.0 if (pred is not None and pred.strip() == str(gold).strip()) else 0.0
    return 1.0 if abs(g - p) < 1e-6 else 0.0


def process_hash_answer(doc, results):
    """Greedy protocol: lm-eval hands one generation per doc, so read results[0].

    If a `repeats: k` protocol is ever adopted for these tasks, use process_hash_answer_avgk
    below AND declare an explicit filter_list -- see the note there.
    """
    return {"exact_match": _score(doc.get("answer", ""), results[0])}


def process_hash_answer_avgk(doc, results):
    """avg@k: score EVERY sampled candidate and average.

    Provided but NOT used by the current task YAMLs (all three are greedy at n=300).
    Adopting it requires adding an explicit `filter_list` with `take_first_k`, or
    lm-eval installs a default `take_first` that discards all but one generation BEFORE
    process_results runs -- the score would carry single-sample variance while being
    labelled avg@k, and the metric key would still read `exact_match,none`.

    Shape trap (the same one hardmath_utils.py documents): with such a filter lm-eval
    hands ONE entry that is itself the list of k strings; without one it is a flat list.
    Flatten so both shapes score every generation.
    """
    flat = []
    for r in results:
        flat.extend(r) if isinstance(r, (list, tuple)) else flat.append(r)
    if not flat:
        return {"exact_match": 0.0}
    gold = doc.get("answer", "")
    return {"exact_match": sum(_score(gold, r) for r in flat) / len(flat)}
