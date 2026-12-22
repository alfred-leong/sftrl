"""Math correctness reward via math-verify.

Handles both math sources (DAPO, DeepScaleR). Parses the gold answer and the
model completion with math-verify and checks symbolic equality. Robust to the two
answer formats in the mixture (``\\boxed{}`` and ``Answer: $x``) because
math-verify's parser extracts the final answer from free text.

math-verify runs on sympy, which is CPU-bound (holds the GIL) and can churn for
minutes on the pathological strings a high-temperature policy emits early in RL --
serial in-process scoring stalled whole GRPO steps. So each completion is verified
in a fresh ``python -c`` **subprocess** with a hard wall-clock timeout (same pattern
as the code sandbox): the subprocess guarantees no hang can wedge the step, and a
thread pool runs them concurrently (threads release the GIL while blocked on the
subprocess). Fresh interpreters also sidestep the spawn/fork hazards of pooling
inside the CUDA/vLLM-initialised training process.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from .utils import completion_text

log = logging.getLogger("sft2rl.rl.rewards.math")

# math_dapo/deepscaler -> symbolic (math-verify); math_gsm8k -> exact `#### N` match.
MATH_VERIFY_SOURCES = ("math_dapo", "math_dapo_proc", "math_deepscaler")
GSM8K_SOURCE = "math_gsm8k"
MATH_SOURCES = MATH_VERIFY_SOURCES + (GSM8K_SOURCE,)

_HASH_RE = re.compile(r"####\s*([^\n]+)")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _norm_num(s: str):
    """Normalize a numeric answer string -> float, or None if not numeric."""
    if s is None:
        return None
    s = s.strip().rstrip(".").replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _gsm8k_extract(text: str):
    """Predicted answer from a GSM8K completion: number after the last `####`,
    else the last number anywhere in the text."""
    m = _HASH_RE.findall(text)
    if m:
        n = _NUM_RE.search(m[-1])
        if n:
            return n.group(0)
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def _gsm8k_score(gold: str, text: str) -> float:
    pred = _gsm8k_extract(text)
    g, p = _norm_num(gold), _norm_num(pred)
    if g is None or p is None:
        # Fall back to exact string match on the normalized token.
        return 1.0 if (pred is not None and pred.strip() == str(gold).strip()) else 0.0
    return 1.0 if abs(g - p) < 1e-6 else 0.0

# Hard per-completion wall-clock (kills a wedged sympy parse/verify) and pool width.
_TIMEOUT = 8
_MAX_WORKERS = 8

# Runs in a throwaway interpreter: read {ans,text} from stdin, print the score.
_VERIFY_SRC = r"""
import sys, json
d = json.loads(sys.stdin.read())
try:
    from math_verify import parse, verify
    gold = parse(str(d["ans"]))
    pred = parse(d["text"])
    print(1.0 if verify(gold, pred) else 0.0)
except Exception:
    print(0.0)
"""


def _score_one(ans: str, text: str, timeout: float) -> float:
    try:
        p = subprocess.run(
            [sys.executable, "-c", _VERIFY_SRC],
            input=json.dumps({"ans": str(ans), "text": text}),
            capture_output=True, text=True, timeout=timeout,
        )
        return float((p.stdout or "").strip() or 0.0)
    except subprocess.TimeoutExpired:
        return 0.0
    except Exception as e:  # noqa: BLE001
        log.debug("math verify subprocess failed: %s", e)
        return 0.0


def make_math_reward(timeout: float = _TIMEOUT, max_workers: int = _MAX_WORKERS):
    def math_reward(*, prompts=None, completions, completion_ids=None,
                    source, answer, **kwargs):
        rewards: list = [None] * len(completions)
        # GSM8K: cheap in-process exact-match on the extracted `#### N`.
        for i, (comp, src, ans) in enumerate(zip(completions, source, answer)):
            if src == GSM8K_SOURCE:
                rewards[i] = _gsm8k_score(ans, completion_text(comp))
        # DAPO/DeepScaleR: symbolic verification in throwaway subprocesses.
        tasks = [
            (i, completion_text(comp), ans)
            for i, (comp, src, ans) in enumerate(zip(completions, source, answer))
            if src in MATH_VERIFY_SOURCES
        ]
        if not tasks:
            return rewards
        with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
            futs = {ex.submit(_score_one, ans, text, timeout): i
                    for i, text, ans in tasks}
            for fut, i in futs.items():
                try:
                    rewards[i] = fut.result()
                except Exception:  # noqa: BLE001
                    rewards[i] = 0.0
        return rewards

    # trl uses the function __name__ to namespace rewards/<name>/mean.
    math_reward.__name__ = "math"
    return math_reward
