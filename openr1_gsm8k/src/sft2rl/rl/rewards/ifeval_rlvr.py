"""Instruction-following reward over Tulu-3 RLVR-IFeval (source ``ifeval_rlvr``).

Each prompt carries exactly ONE verifiable constraint, so this reward is BINARY
(1.0 satisfied / 0.0 not) — in contrast to `ifeval_reward.py`, whose google-IFEval
prompts carry 1-3 instructions and yield a fractional score.

The dataset's `ground_truth` blob is forwarded verbatim as the ``ifeval_rlvr_gt``
column (a JSON string holding ``func_name`` plus that function's kwargs); the
validators live in `ifeval_rlvr_lib.py`.
"""

from __future__ import annotations

import json
import logging

from .ifeval_rlvr_lib import IF_FUNCTIONS_MAP
from .utils import completion_text

log = logging.getLogger("sft2rl.rl.rewards.ifeval_rlvr")

# ground_truth keys that name the constraint rather than parameterise it
_NON_ARG_KEYS = {"func_name"}


def score_one(text: str, ground_truth) -> float:
    """Score a single response against one RLVR-IFeval ground_truth blob.

    ``ground_truth`` may be the JSON string straight from the dataset or an
    already-parsed dict. Unknown functions and validator errors score 0.0 rather
    than aborting a rollout.
    """
    if isinstance(ground_truth, str):
        try:
            ground_truth = json.loads(ground_truth)
        except (ValueError, TypeError):
            return 0.0
    if not isinstance(ground_truth, dict):
        return 0.0

    func_name = ground_truth.get("func_name")
    func = IF_FUNCTIONS_MAP.get(func_name)
    if func is None:
        log.debug("unknown RLVR-IFeval func_name: %s", func_name)
        return 0.0

    # Upstream stores every possible parameter on every row, nulling the unused
    # ones; drop those so each validator receives only its own kwargs.
    kwargs = {k: v for k, v in ground_truth.items()
              if k not in _NON_ARG_KEYS and v is not None}
    try:
        return 1.0 if func(text, **kwargs) else 0.0
    except Exception as e:  # noqa: BLE001 - a malformed row must not kill the run
        log.debug("RLVR-IFeval check failed for %s: %s", func_name, e)
        return 0.0


def ifeval_rlvr_reward(*, prompts=None, completions, completion_ids=None,
                       source, ifeval_rlvr_gt, **kwargs):
    rewards = []
    for i, (comp, src) in enumerate(zip(completions, source)):
        if src != "ifeval_rlvr":
            rewards.append(None)
            continue
        rewards.append(score_one(completion_text(comp), ifeval_rlvr_gt[i]))
    return rewards


ifeval_rlvr_reward.__name__ = "ifeval_rlvr"
