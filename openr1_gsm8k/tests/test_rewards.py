"""Unit tests for GRPO reward functions + the code sandbox.

Run in the sft2rl-rl env:
    PYTHONPATH=src python -m pytest tests/test_rewards.py -q
or standalone:
    PYTHONPATH=src python tests/test_rewards.py
"""

from __future__ import annotations

import time

from sft2rl.rl.rewards.code_reward import make_code_reward
from sft2rl.rl.rewards.diversity import make_diversity_metric
from sft2rl.rl.rewards.ifeval_reward import ifeval_reward
from sft2rl.rl.rewards.math_reward import make_math_reward
from sft2rl.rl.rewards.sandbox import outputs_match, run_stdin


def test_math_reward_correct_and_wrong():
    math_reward = make_math_reward()
    comps = [
        [{"role": "assistant", "content": "We compute... so \\boxed{34}."}],
        [{"role": "assistant", "content": "I think it is \\boxed{35}."}],
        [{"role": "assistant", "content": "irrelevant"}],
    ]
    out = math_reward(completions=comps,
                      source=["math_dapo", "math_deepscaler", "code"],
                      answer=["34", "34", "x"])
    assert out[0] == 1.0, out
    assert out[1] == 0.0, out
    assert out[2] is None, out


def test_math_reward_routes_dapo_processed():
    """Study E's source key must reach the math-verify path, not fall through to None.

    A silent None here would mean GRPO trains on an all-N/A reward and learns nothing.
    Also covers the long-CoT shape: the answer lives after a </think> block.
    """
    math_reward = make_math_reward()
    comps = [
        [{"role": "assistant",
          "content": "<think>\nlots of reasoning\n</think>\n\nSo the answer is \\boxed{34}."}],
        [{"role": "assistant",
          "content": "<think>\nreasoning\n</think>\n\nTherefore \\boxed{99}."}],
        [{"role": "assistant", "content": "\\boxed{34}"}],
    ]
    out = math_reward(completions=comps,
                      source=["math_dapo_proc", "math_dapo_proc", "ifeval_rlvr"],
                      answer=["34", "34", "34"])
    assert out[0] == 1.0, out
    assert out[1] == 0.0, out
    assert out[2] is None, out


def test_sandbox_basic_and_timeout():
    # correct program
    out, status = run_stdin("a,b=map(int,input().split())\nprint(a+b)", "2 3\n")
    assert status == "ok" and outputs_match(out, "5\n"), (status, out)
    # infinite loop must be killed by timeout, not hang the test
    t0 = time.time()
    out, status = run_stdin("while True:\n    pass", "", timeout=3, cpu_s=3)
    assert status in ("timeout", "error"), status
    assert time.time() - t0 < 15, "sandbox did not bound runtime"
    # memory bomb must be caught (RLIMIT_AS), not OOM the box
    out, status = run_stdin("x=' '*(10**10)\nprint(len(x))", "", mem_mb=256)
    assert status in ("error", "timeout"), status


def test_code_reward_fraction():
    code_reward = make_code_reward(timeout=5)
    # each completion is itself a list of message dicts (conversational format)
    good = [{"role": "assistant", "content":
             "```python\na,b=map(int,input().split())\nprint(a+b)\n```"}]
    bad = [{"role": "assistant", "content": "```python\nprint(0)\n```"}]
    tests = '[{"input": "2 3\\n", "output": "5\\n"}, {"input": "10 5\\n", "output": "15\\n"}]'
    out = code_reward(completions=[good, bad], source=["code", "code"],
                      tests=[tests, tests])
    assert out[0] == 1.0, out
    assert out[1] == 0.0, out
    # non-code routed to None
    out2 = code_reward(completions=[good], source=["math_dapo"], tests=[tests])
    assert out2[0] is None


def test_ifeval_reward_no_comma():
    no_comma = [{"role": "assistant", "content": "This sentence has no commas at all"}]
    with_comma = [{"role": "assistant", "content": "This, sentence, has commas"}]
    instrs = '["punctuation:no_comma"]'
    kw = '[{}]'
    out = ifeval_reward(prompts=[[{"role": "user", "content": "x"}]] * 2,
                        completions=[no_comma, with_comma],
                        source=["ifeval", "ifeval"],
                        ifeval_instructions=[instrs, instrs],
                        ifeval_kwargs=[kw, kw])
    assert out[0] == 1.0, out
    assert out[1] == 0.0, out


def test_diversity_logs_and_returns_none():
    logged = {}
    div = make_diversity_metric(num_generations=2)
    comps = [[{"role": "assistant", "content": "a b c d"}],
             [{"role": "assistant", "content": "a b c d"}]]
    out = div(completions=comps, source=["code", "code"],
              log_metric=lambda k, v: logged.__setitem__(k, v))
    assert out == [None, None]
    assert "diversity/unique_frac" in logged
    assert logged["diversity/unique_frac"] == 0.5  # 1 unique of 2


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print("ALL REWARD TESTS PASSED")
