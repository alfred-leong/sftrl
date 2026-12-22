from src.reward import compute_score, extract_answer, grade


def test_extract_last_boxed_after_think():
    r = "<think>\nmaybe \\boxed{3}\n</think>\nSo the answer is \\boxed{\\frac{1}{2}}."
    assert extract_answer(r) == "\\frac{1}{2}"


def test_unclosed_think_scores_zero():
    assert extract_answer("<think>\n... \\boxed{4}") is None
    assert compute_score("x", "<think>\n... \\boxed{4}", "4") == 0.0


def test_no_think_uses_whole_text():
    assert compute_score("x", "The answer is \\boxed{4}.", "4") == 1.0


def test_nested_braces_and_equivalence():
    assert extract_answer("</think> \\boxed{\\sqrt{2}+\\frac{a}{b}}") == "\\sqrt{2}+\\frac{a}{b}"
    assert compute_score("x", "</think> \\boxed{0.5}", "\\frac{1}{2}") == 1.0
    assert compute_score("x", "</think> \\boxed{\\dfrac{1}{2}}", "\\frac12") == 1.0
    assert compute_score("x", "</think> \\boxed{3}", "4") == 0.0


def test_no_boxed_is_wrong():
    assert grade("</think> the answer is 4", "4") == {"correct": False, "extracted": None}


def test_thread_path_matches_and_times_out():
    import threading
    import src.grader as R
    res = {}

    def run():
        res["ok"] = R.compute_score("x", "</think> \\boxed{\\frac{1}{2}}", "0.5")
        old = R.HARD_TIMEOUT_S
        R.HARD_TIMEOUT_S = 0.01                     # force the timeout path
        res["to"] = R.grade_safe("</think> \\boxed{3^{3^{3^{3}}}}", "1")
        R.HARD_TIMEOUT_S = old
        res["after"] = R.compute_score("x", "</think> \\boxed{4}", "4")   # pool recovered
    t = threading.Thread(target=run)
    t.start()
    t.join(120)
    assert res["ok"] == 1.0
    assert res["to"]["correct"] is False
    assert res["after"] == 1.0
