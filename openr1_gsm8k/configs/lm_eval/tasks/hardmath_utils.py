"""Scoring + doc-filtering for harder math benchmarks, reusing the MATH-500 math_verify
path (wrap gold in \\boxed{}, let math_verify extract the model's boxed answer). Different
benchmarks store the gold under different field names, so we expose one process_results per
field name. See math500_utils.py for the rationale.
"""
from math_verify import parse, verify


def _score(gold, candidate):
    try:
        return 1.0 if verify(parse(r"\boxed{" + str(gold) + "}"), parse(candidate)) else 0.0
    except Exception:
        return 0.0


def _make(field):
    def process(doc, results):
        g = doc.get(field, "")
        if isinstance(g, list):
            g = g[0] if g else ""
        return {"exact_match": _score(g, results[0])}
    return process


process_answer = _make("answer")              # AMC, Omni-MATH, MATH-500
process_Answer = _make("Answer")              # AIME_2024 (capitalized field)
process_final_answer = _make("final_answer")  # OlympiadBench


def _make_avgk(field):
    """avg@k: score EVERY sampled candidate and average.

    lm-eval's `repeats: k` runs each doc k times and hands process_results all k
    generations. The _make() family above reads results[0] only, which would score one
    sample k times and report it as if it were avg@k -- the number would look like a
    k-sample average while carrying single-sample variance.

    Study E needs this because AIME-2024/2025 are 30 problems and AMC-2023 is 40: at
    n=30 a single greedy pass moves 3.3 points per problem, far too coarse to separate
    adjacent SFT doses.
    """
    def process(doc, results):
        g = doc.get(field, "")
        if isinstance(g, list):
            g = g[0] if g else ""
        # Shape trap: with a filter that keeps k generations (take_first_k), lm-eval
        # hands process_results ONE filtered entry that is itself the list of k strings
        # (results == [[gen1..genk]]); without such a filter it is a flat list of
        # strings. Scoring the nested form unflattened passes a LIST into
        # math_verify.parse, which raises, and _score's except turns every doc into a
        # silent 0.0 — the whole benchmark reads exactly 0. Flatten so both shapes
        # score every generation.
        flat = []
        for r in results:
            if isinstance(r, (list, tuple)):
                flat.extend(r)
            else:
                flat.append(r)
        if not flat:
            return {"exact_match": 0.0}
        scores = [_score(g, r) for r in flat]
        return {"exact_match": sum(scores) / len(scores)}
    return process


process_answer_avgk = _make_avgk("answer")    # amc23, aime25, minervamath
process_Answer_avgk = _make_avgk("Answer")    # AIME_2024 (capitalized field)


def filter_level5(dataset):
    """MATH-500 hardest slice (level 5) — a less-saturated subset of the same data."""
    return dataset.filter(lambda x: x.get("level") == 5)
