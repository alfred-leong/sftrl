"""ChatML template + EOS handling for the Qwen3-4B-**Base** paper-datasets runs.

The base model is pretraining-only: it ships NO chat template and its EOS is
``<|endoftext|>``. We adopt the "balance-budget" paper's plain ChatML template
(system/user/assistant turns delimited by ``<|im_start|>role\\n ... <|im_end|>``)
and drive it end-to-end ourselves — SFT tokenization, GRPO rollouts, and eval all
attach the SAME template so the format is identical at every stage.

CRITICAL: generation must terminate on ``<|im_end|>``. The base tokenizer's EOS is
``<|endoftext|>``, so we retarget EOS to ``<|im_end|>`` (id 151645, already a single
token in the Qwen3 vocab) wherever a tokenizer/model is used for generation. SFT
supervises the literal ``<|im_end|>`` token, so the policy learns to emit it; the
retargeted EOS then makes samplers stop there. (This is the same non-termination
failure mode that the thinking-mode saga in the instruct study hinged on.)
"""

from __future__ import annotations

import logging

log = logging.getLogger("sft2rl.chatml")

# The paper's ChatML template (verbatim from balance-budget
# tuning/evaluation/config.py CHATML_TEMPLATE). No BOS; turns end with <|im_end|>.
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "{{'<|im_start|>user\n' + message['content'] + '<|im_end|>\n'}}"
    "{% elif message['role'] == 'assistant' %}"
    "{{'<|im_start|>assistant\n' + message['content'] + '<|im_end|>\n' }}"
    "{% else %}"
    "{{ '<|im_start|>system\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{% endif %}"
)

IM_END = "<|im_end|>"


def attach_chatml(tokenizer):
    """Attach the ChatML template and retarget EOS to ``<|im_end|>`` (idempotent).

    Returns the same tokenizer. Keeps ``pad_token`` distinct (``<|endoftext|>`` on
    the base) so padding never collides with the generation stop token.
    """
    tokenizer.chat_template = CHATML_TEMPLATE
    im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
    if im_end_id is None or im_end_id == tokenizer.unk_token_id:
        raise ValueError(
            f"{IM_END} is not a single token in this tokenizer (got id {im_end_id}); "
            "ChatML requires it in-vocab."
        )
    tokenizer.eos_token = IM_END
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def sync_model_eos(model, tokenizer):
    """Point a model's config + generation_config EOS at the tokenizer's EOS.

    Call after loading any model that will GENERATE (GRPO policy, eval, merge
    output) so sampling stops on ``<|im_end|>`` rather than the base ``<|endoftext|>``.
    """
    eos_id = tokenizer.eos_token_id
    model.config.eos_token_id = eos_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.eos_token_id = eos_id
        if model.generation_config.pad_token_id is None:
            model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model
