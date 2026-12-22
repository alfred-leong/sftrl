"""Code correctness reward: run candidate Python against stdin/stdout tests.

Reward = fraction of (sampled) tests passed (0..1). Extracts the program from a
```python ... ``` block (falls back to the whole completion). Each test feeds
``input`` to stdin and compares stdout to ``output`` (whitespace-normalized).

Throughput matters a lot here: early in RL the policy emits programs that loop or
block on stdin, so every test hits the sandbox timeout. Problems carry a median of
~20 tests, so a naive serial loop is up to 20*timeout **per completion** and stalls
whole GRPO steps. Two guards: (1) evenly subsample at most ``max_tests`` tests per
problem (an unbiased estimate of the pass fraction is enough for the reward), and
(2) run every (completion, test) sandbox call in one bounded thread pool so they
execute concurrently (subprocess.run releases the GIL; the sandbox isolates each).
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

from .sandbox import outputs_match, run_stdin
from .utils import completion_text

log = logging.getLogger("sft2rl.rl.rewards.code")

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str:
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        return blocks[-1].strip()  # last fenced block (final answer)
    return text.strip()


def _sample_tests(tests: list, k: int) -> list:
    """Evenly-spaced subsample of at most k tests (deterministic, spans the set)."""
    if k <= 0 or len(tests) <= k:
        return tests
    stride = len(tests) / k
    return [tests[int(i * stride)] for i in range(k)]


def _run_test(code: str, t: dict, timeout: float, mem_mb: int) -> int:
    out, status = run_stdin(code, t.get("input", ""), timeout=timeout, mem_mb=mem_mb)
    return 1 if (status == "ok" and outputs_match(out, t.get("output", ""))) else 0


def make_code_reward(timeout: float = 4.0, mem_mb: int = 1024,
                     max_tests: int = 6, max_workers: int = 32):
    def code_reward(*, prompts=None, completions, completion_ids=None,
                    source, tests, **kwargs):
        # Non-code items stay None (registry routes by source). Flatten every
        # (completion, sampled-test) pair into ONE bounded pool so all sandbox runs
        # in the batch execute concurrently instead of serially per completion.
        rewards: list = [None] * len(completions)
        n_tests: dict[int, int] = {}
        jobs: list[tuple[int, str, dict]] = []
        for i, (comp, src, ts) in enumerate(zip(completions, source, tests)):
            if src != "code":
                continue
            try:
                test_list = json.loads(ts) if isinstance(ts, str) else (ts or [])
            except Exception:  # noqa: BLE001
                rewards[i] = 0.0
                continue
            if not test_list:
                rewards[i] = 0.0
                continue
            sampled = _sample_tests(test_list, max_tests)
            code = extract_code(completion_text(comp))
            if not code:
                rewards[i] = 0.0
                continue
            n_tests[i] = len(sampled)
            for t in sampled:
                jobs.append((i, code, t))

        if jobs:
            passed: dict[int, int] = {i: 0 for i in n_tests}
            with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as ex:
                futs = {ex.submit(_run_test, code, t, timeout, mem_mb): i
                        for i, code, t in jobs}
                for fut, i in futs.items():
                    try:
                        passed[i] += fut.result()
                    except Exception:  # noqa: BLE001
                        pass
            for i, tot in n_tests.items():
                rewards[i] = passed[i] / tot if tot else 0.0
        return rewards

    code_reward.__name__ = "code"
    return code_reward
