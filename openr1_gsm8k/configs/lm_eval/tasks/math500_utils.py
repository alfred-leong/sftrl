"""MATH-500 scoring via math_verify (sympy-based equivalence) — the same verifier used by
the RL math reward. Robust where lm-eval's built-ins fail: minerva_math500 has an
antlr4==4.11 pin that conflicts with our math-verify stack, and hendrycks_math500's string
matcher gives false negatives (e.g. \\left(...\\right) vs (...), p-q, tuples). We wrap the
gold answer in \\boxed{} so math_verify parses it as math, and let math_verify extract the
model's \\boxed{} answer from the (post-</think>) candidate.
"""
from math_verify import parse, verify


def process_results(doc, results):
    candidate = results[0]
    gold = str(doc.get("answer", ""))
    try:
        ok = bool(verify(parse(r"\boxed{" + gold + "}"), parse(candidate)))
    except Exception:
        ok = False
    return {"exact_match": 1.0 if ok else 0.0}
