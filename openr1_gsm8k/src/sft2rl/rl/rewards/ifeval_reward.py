"""Instruction-following reward (IFEval), strict instruction-level following rate.

Uses the vendored google-research ``instruction_following_eval`` verifiers
(ifeval_lib/). Reward = fraction of the prompt's instructions that the completion
strictly satisfies (a dense [0,1] signal). Matches the standard IFEval strict
instruction-level metric so the reward is consistent with the benchmark.
"""

from __future__ import annotations

import json
import logging

from .ifeval_lib import instructions_registry
from .utils import completion_text

log = logging.getLogger("sft2rl.rl.rewards.ifeval")


def _prompt_text(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):  # conversational
        return "\n".join(str(m.get("content", "")) for m in prompt
                         if isinstance(m, dict))
    return str(prompt)


def _follow_fraction(response: str, instr_ids, kw_list, prompt_text) -> float:
    if not instr_ids:
        return 0.0
    followed = 0
    for j, inst_id in enumerate(instr_ids):
        cls = instructions_registry.INSTRUCTION_DICT.get(inst_id)
        if cls is None:
            continue
        inst = cls(inst_id)
        kw = kw_list[j] if j < len(kw_list) else {}
        kw = {k: v for k, v in (kw or {}).items() if v is not None}
        try:
            inst.build_description(**kw)
            args = inst.get_instruction_args()
            if args and "prompt" in args:
                inst.build_description(prompt=prompt_text)
            ok = bool(response.strip()) and inst.check_following(response)
        except Exception as e:  # noqa: BLE001
            log.debug("ifeval check failed for %s: %s", inst_id, e)
            ok = False
        followed += int(bool(ok))
    return followed / len(instr_ids)


def ifeval_reward(*, prompts=None, completions, completion_ids=None,
                  source, ifeval_instructions, ifeval_kwargs, **kwargs):
    rewards = []
    for i, (comp, src) in enumerate(zip(completions, source)):
        if src != "ifeval":
            rewards.append(None)
            continue
        text = completion_text(comp)
        try:
            instr_ids = json.loads(ifeval_instructions[i]) if ifeval_instructions[i] else []
            kw_list = json.loads(ifeval_kwargs[i]) if ifeval_kwargs[i] else []
        except Exception:  # noqa: BLE001
            rewards.append(0.0)
            continue
        ptext = _prompt_text(prompts[i]) if prompts is not None else ""
        rewards.append(_follow_fraction(text, instr_ids, kw_list, ptext))
    return rewards


ifeval_reward.__name__ = "ifeval"
