"""Per-dataset reward functions for GRPO.

Each reward function follows trl's contract: it is called with
``(prompts, completions, completion_ids, **reward_kwargs)`` where every non-
``prompt``/``completion`` dataset column (``source``, ``answer``, ``tests``,
``ifeval_*``) arrives as a list aligned to the ``B*G`` batch, plus trl-injected
kwargs (``trainer_state``, ``log_metric``, ``log_extra``). A function returns a
float per row it handles and ``None`` for rows whose ``source`` doesn't match —
trl treats ``None`` as "not applicable" (NaN, excluded from that row's reward),
which is the multi-task routing mechanism.
"""

from .registry import build_reward_funcs

__all__ = ["build_reward_funcs"]
