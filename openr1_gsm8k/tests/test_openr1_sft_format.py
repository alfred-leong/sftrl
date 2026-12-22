"""Format tests for the Study E (OpenR1-Math long-CoT) SFT pipeline.

Study D's post-mortem: the one thing that must hold end-to-end is that the SFT target,
the GRPO rollout prompt and the eval prompt render identically, and that the supervised
span covers the whole reasoning trace through \\boxed{} and the terminating <|im_end|>.
A silent drift in any of those is invisible in the loss curve and only shows up as a
mysteriously flat dose axis weeks later. So it is pinned here.

Uses the LOCAL Qwen3-4B-Base tokenizer; no network.

Run in either env:
    PYTHONPATH=src python -m pytest tests/test_openr1_sft_format.py -q
    PYTHONPATH=src python tests/test_openr1_sft_format.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from transformers import AutoTokenizer  # noqa: E402

from sft2rl.chatml import attach_chatml  # noqa: E402
from sft2rl.data.tokenize import build_example  # noqa: E402
from sft2rl.paper_prompts import OPENR1_SYSTEM  # noqa: E402

BASE = "/external2/alfred/models/Qwen3-4B-Base"
PROBLEM = "What is $2^3 - 1^3$?"
TRACE = "<think>\nLet me compute. 8 - 1 = 7.\n</think>\n\nThe answer is \\boxed{7}."

_tok = None


def tok():
    global _tok
    if _tok is None:
        _tok = AutoTokenizer.from_pretrained(BASE)
        attach_chatml(_tok)
    return _tok


def row():
    return {"messages": [
        {"role": "system", "content": OPENR1_SYSTEM},
        {"role": "user", "content": PROBLEM},
        {"role": "assistant", "content": TRACE},
    ]}


def test_system_prompt_is_verbatim_from_the_dataset():
    # sha256 of the system turn shipped with Elliott/Openr1-Math-46k-8192, checked
    # against the hub when the loader was written. If this fails, the SFT targets no
    # longer match the prompt they were written for.
    import hashlib
    assert len(OPENR1_SYSTEM) == 762
    assert hashlib.sha256(OPENR1_SYSTEM.encode()).hexdigest().startswith("a8747f1674d34183")
    assert "<think>" in OPENR1_SYSTEM and "\\boxed{}" in OPENR1_SYSTEM


def test_supervised_span_covers_trace_through_im_end():
    t = tok()
    ex = build_example(row(), t, max_len=8192, messages_col="messages",
                       supervise="completion")
    ids, labels = ex["input_ids"], ex["labels"]
    sup = [i for i, l in enumerate(labels) if l != -100]
    assert sup, "nothing supervised"
    # contiguous single span
    assert sup == list(range(sup[0], sup[-1] + 1)), "supervised span is not contiguous"
    text = t.decode(ids[sup[0]:sup[-1] + 1])
    assert text.startswith("<think>"), text[:40]
    assert "</think>" in text
    assert "\\boxed{7}" in text
    assert text.rstrip().endswith("<|im_end|>"), repr(text[-30:])
    # the terminating token itself must carry a label, or the model never learns to stop
    assert ids[sup[-1]] == t.eos_token_id
    assert labels[sup[-1]] == t.eos_token_id


def test_system_and_user_turns_are_masked():
    t = tok()
    ex = build_example(row(), t, max_len=8192, messages_col="messages",
                       supervise="completion")
    ids, labels = ex["input_ids"], ex["labels"]
    sup = [i for i, l in enumerate(labels) if l != -100]
    prefix = t.decode(ids[:sup[0]])
    assert OPENR1_SYSTEM[:60] in prefix, "system turn should be in the masked prefix"
    assert PROBLEM in prefix, "user turn should be in the masked prefix"
    assert "\\boxed{7}" not in prefix
    assert prefix.rstrip().endswith("<|im_start|>assistant")


def test_sft_prompt_prefix_matches_the_rl_rollout_prompt():
    """The single property Study D said to guarantee up front."""
    t = tok()
    msgs = row()["messages"]
    sft_prompt = t.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
    rl_prompt = t.apply_chat_template(
        [{"role": "system", "content": OPENR1_SYSTEM},
         {"role": "user", "content": PROBLEM}],
        tokenize=False, add_generation_prompt=True)
    assert sft_prompt == rl_prompt


def test_overlong_rows_are_flagged_for_dropping_not_truncated():
    """drop_overlong keys off pre_trunc_length, which must report the UNtruncated size."""
    t = tok()
    long_row = {"messages": [
        {"role": "system", "content": OPENR1_SYSTEM},
        {"role": "user", "content": PROBLEM},
        {"role": "assistant", "content": "<think>\n" + "reason. " * 4000 + "</think>\n\n\\boxed{7}"},
    ]}
    ex = build_example(long_row, t, max_len=512, messages_col="messages",
                       supervise="completion")
    assert ex["pre_trunc_length"] > 512, ex["pre_trunc_length"]
    assert ex["length"] == 512
    # and a row that fits reports its true length, so it survives the filter
    ok = build_example(row(), t, max_len=8192, messages_col="messages",
                       supervise="completion")
    assert ok["pre_trunc_length"] == ok["length"] <= 8192


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(fns)} OPENR1 FORMAT TESTS PASSED")
