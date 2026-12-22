"""Assemble the trl ``reward_funcs`` list (+ weights) from config.

Each real reward func is wrapped so that — in addition to returning per-row
rewards — it logs per-source group-mean reward via trl's ``log_metric`` callback
(``reward/<source>``). Because trl prefixes eval metrics with ``eval_``, this gives
clean per-benchmark curves (``eval_reward/code``, ``eval_reward/math_dapo``, ...)
from a single mixed eval set, sidestepping the dict-eval namespacing collision.
"""

from __future__ import annotations

from .code_reward import make_code_reward
from .diversity import make_diversity_metric
from .ifeval_reward import ifeval_reward
from .ifeval_rlvr import ifeval_rlvr_reward
from .math_reward import make_math_reward
from .utils import group_means_by_source


def _with_source_logging(func, num_generations):
    def wrapped(*, prompts=None, completions, completion_ids=None, **kwargs):
        rewards = func(prompts=prompts, completions=completions,
                       completion_ids=completion_ids, **kwargs)
        log_metric = kwargs.get("log_metric")
        source = kwargs.get("source")
        if log_metric is not None and source is not None:
            for src, means in group_means_by_source(
                    rewards, source, num_generations).items():
                log_metric(f"reward/{src}", sum(means) / len(means))
        return rewards

    wrapped.__name__ = func.__name__  # trl namespaces rewards/<name>/mean
    return wrapped


# Which config sources each reward family handles. A reward func is included only
# if the run's `data.sources` intersects its set -> a 2-task run (math_gsm8k +
# ifeval) gets [math, ifeval]; the legacy 4-source run gets [math, code, ifeval].
_REWARD_SOURCES = {
    "math": {"math_dapo", "math_dapo_proc", "math_deepscaler", "math_gsm8k"},
    "code": {"code"},
    "ifeval": {"ifeval"},
    "ifeval_rlvr": {"ifeval_rlvr"},
}


def build_reward_funcs(cfg):
    """Return (reward_funcs, reward_weights) for GRPOTrainer.

    Includes only the reward families whose sources appear in ``cfg.data.sources``
    (order: math, code, ifeval), plus the diversity hook last if enabled. Any
    provided ``reward_weights`` must match the number of INCLUDED real funcs.
    """
    ng = cfg.grpo.num_generations
    active = set(cfg.data.sources)
    builders = {
        "math": lambda: _with_source_logging(make_math_reward(), ng),
        "code": lambda: _with_source_logging(make_code_reward(), ng),
        "ifeval": lambda: _with_source_logging(ifeval_reward, ng),
        "ifeval_rlvr": lambda: _with_source_logging(ifeval_rlvr_reward, ng),
    }
    names, funcs = [], []
    for name in ("math", "code", "ifeval", "ifeval_rlvr"):
        if _REWARD_SOURCES[name] & active:
            names.append(name)
            funcs.append(builders[name]())

    weights = cfg.grpo.reward_weights
    if weights is not None and len(weights) != len(names):
        raise ValueError(
            f"reward_weights must have length {len(names)} {names}, got {weights}")
    if cfg.grpo.log_diversity:
        funcs.append(make_diversity_metric(ng))
        if weights is not None:
            weights = list(weights) + [1.0]
    return funcs, weights
