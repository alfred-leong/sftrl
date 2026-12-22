"""Unit tests for the Tulu-3 RLVR-IFeval validators + reward wrapper.

One satisfying and one violating case for each of the 24 validators, so a silent
semantic drift (tolerances, split rules, case-sensitivity) fails loudly here rather
than quietly changing what GRPO optimizes.

Run in the sft2rl-rl env:
    PYTHONPATH=src python -m pytest tests/test_ifeval_rlvr.py -q
or standalone:
    PYTHONPATH=src python tests/test_ifeval_rlvr.py
"""

from __future__ import annotations

import json

from sft2rl.rl.rewards.ifeval_rlvr import ifeval_rlvr_reward, score_one
from sft2rl.rl.rewards.ifeval_rlvr_lib import IF_FUNCTIONS_MAP as F


def test_verify_keywords():
    assert F["verify_keywords"]("Alpha and BETA here", ["alpha", "beta"])
    assert not F["verify_keywords"]("only alpha here", ["alpha", "beta"])


def test_verify_keyword_frequency():
    # word-boundary + case-insensitive: "Cat cat" is 2, "cats" does not count
    assert F["verify_keyword_frequency"]("Cat cat cats", "cat", 2)
    assert not F["verify_keyword_frequency"]("cat cat cat", "cat", 2)


def test_validate_forbidden_words():
    assert F["validate_forbidden_words"]("a clean sentence", ["evil", "bad"])
    assert not F["validate_forbidden_words"]("quite BAD really", ["bad"])


def test_verify_letter_frequency():
    # case-sensitive raw count
    assert F["verify_letter_frequency"]("hello world", "l", 3)
    assert not F["verify_letter_frequency"]("hello world", "L", 3)


def test_verify_paragraph_count():
    assert F["verify_paragraph_count"]("First\n* * *\nSecond", 2)
    assert not F["verify_paragraph_count"]("First\n* * *\nSecond", 3)
    # an empty segment invalidates regardless of count
    assert not F["verify_paragraph_count"]("First\n* * *\n* * *\nThird", 3)


def test_validate_word_constraint():
    ten = " ".join(["w"] * 10)
    assert F["validate_word_constraint"](ten, 5, "at least")
    assert not F["validate_word_constraint"](ten, 15, "at least")
    assert F["validate_word_constraint"](ten, 15, "at most")
    # 'around' tolerance is +-10% of N, min 1  -> N=10 allows 9..11
    assert F["validate_word_constraint"](ten, 11, "around")
    assert not F["validate_word_constraint"](ten, 13, "around")
    assert not F["validate_word_constraint"](ten, 10, "exactly")  # unknown quantifier


def test_verify_sentence_constraint():
    three = "One thing. Two things. Three things."
    assert F["verify_sentence_constraint"](three, 3, "at least")
    # 'around' tolerance is +-1 sentence (NOT 10%)
    assert F["verify_sentence_constraint"](three, 4, "around")
    assert not F["verify_sentence_constraint"](three, 5, "around")
    assert not F["verify_sentence_constraint"](three, 2, "at most")


def test_validate_paragraphs():
    text = "Alpha para\n\nBravo para\n\nCharlie para"
    assert F["validate_paragraphs"](text, 3, "Bravo", 2)
    assert not F["validate_paragraphs"](text, 3, "Zulu", 2)
    assert not F["validate_paragraphs"](text, 2, "Bravo", 2)


def test_verify_postscript():
    assert F["verify_postscript"]("Body text\nPS: an afterthought", "PS:")
    assert not F["verify_postscript"]("Body text\nPS:", "PS:")   # marker alone
    assert not F["verify_postscript"]("no marker here", "PS:")


def test_validate_placeholders():
    assert F["validate_placeholders"]("Send to [name] at [address]", 2)
    assert not F["validate_placeholders"]("Send to [name]", 2)


def test_verify_bullet_points():
    assert F["verify_bullet_points"]("* one\n- two", 2)
    assert not F["verify_bullet_points"]("* one\n- two", 3)


def test_validate_title():
    assert F["validate_title"]("<<Ode to Joy>>\nbody")
    assert not F["validate_title"]("Ode to Joy\nbody")


def test_validate_choice():
    # dataset stores options as a comma-separated STRING; we split it (see lib docstring)
    assert F["validate_choice"]("I pick b) for this", "a), b), c)")
    assert not F["validate_choice"]("none of them apply", "a), b), c)")
    assert F["validate_choice"]("answer: yes", ["yes", "no"])


def test_validate_highlighted_sections():
    assert F["validate_highlighted_sections"]("*one* and *two*", 2)
    assert not F["validate_highlighted_sections"]("*one* only", 2)


def test_validate_sections():
    text = "Section: a\nSection: b"
    assert F["validate_sections"](text, 2, "Section:")
    assert not F["validate_sections"](text, 3, "Section:")


def test_validate_json_format():
    assert F["validate_json_format"]('{"a": 1}')
    assert not F["validate_json_format"]("not json at all")


def test_validate_repeat_prompt():
    assert F["validate_repeat_prompt"]("Do the thing. Here is my answer.", "Do the thing.")
    assert not F["validate_repeat_prompt"]("Here is my answer.", "Do the thing.")


def test_validate_two_responses():
    assert F["validate_two_responses"]("first\n******\nsecond")
    assert not F["validate_two_responses"]("same\n******\nsame")     # identical halves
    assert not F["validate_two_responses"]("only one response")


def test_validate_uppercase():
    assert F["validate_uppercase"]("ALL CAPS 123!")
    assert not F["validate_uppercase"]("Not All Caps")


def test_validate_lowercase():
    assert F["validate_lowercase"]("all lower 123!")
    assert not F["validate_lowercase"]("Not All Lower")


def test_validate_frequency_capital_words():
    text = "THIS IS LOUD but this is not"          # 3 all-caps words
    assert F["validate_frequency_capital_words"](text, 3, "at least")
    assert F["validate_frequency_capital_words"](text, 3, "around")
    assert not F["validate_frequency_capital_words"](text, 5, "around")
    assert not F["validate_frequency_capital_words"](text, 2, "at most")


def test_validate_end():
    assert F["validate_end"]("...and that is that.", "that is that.")
    assert not F["validate_end"]("that is that. plus more", "that is that.")


def test_validate_quotation():
    assert F["validate_quotation"]('"wrapped fully"')
    assert not F["validate_quotation"]('"missing close')


def test_validate_no_commas():
    assert F["validate_no_commas"]("no commas here at all")
    assert not F["validate_no_commas"]("this, has one")


def test_all_24_functions_covered():
    """Every validator the dataset can name must be implemented and tested."""
    assert len(F) == 24, sorted(F)
    tested = {n[len("test_"):] for n in globals() if n.startswith("test_")}
    missing = set(F) - tested
    assert not missing, f"validators with no test: {sorted(missing)}"


# ---- reward-wrapper level ---------------------------------------------------

def test_score_one_parses_dataset_shaped_ground_truth():
    # upstream nulls every unused parameter on every row; those must be dropped
    gt = json.dumps({"func_name": "validate_lowercase", "N": None, "quantifier": None,
                     "end_phrase": None, "keyword_list": None})
    assert score_one("all lowercase text", gt) == 1.0
    assert score_one("Has Capitals", gt) == 0.0


def test_score_one_is_defensive():
    assert score_one("x", "not-json") == 0.0
    assert score_one("x", json.dumps({"func_name": "no_such_func"})) == 0.0
    # wrong arg types must score 0, not raise
    assert score_one("x", json.dumps({"func_name": "verify_letter_frequency",
                                      "letter": "too long", "N": 1})) == 0.0


def test_reward_routes_by_source_and_is_binary():
    comps = [
        [{"role": "assistant", "content": "all lowercase"}],
        [{"role": "assistant", "content": "NOT LOWERCASE"}],
        [{"role": "assistant", "content": "ignored, other source"}],
    ]
    gt = json.dumps({"func_name": "validate_lowercase"})
    out = ifeval_rlvr_reward(completions=comps,
                             source=["ifeval_rlvr", "ifeval_rlvr", "math_gsm8k"],
                             ifeval_rlvr_gt=[gt, gt, ""])
    assert out == [1.0, 0.0, None], out


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"ALL {len(fns)} RLVR-IFEVAL TESTS PASSED")
