"""Model + tokenizer loading and LoRA wrapping for Qwen3.5-4B.

Qwen3.5-4B is a hybrid model (`qwen3_5`, 24 linear-attention + 8 full-attention
layers). Notes that drove this module:
  * `attn_implementation="flash_attention_2"` only affects the full-attention
    layers; if flash-attn is unavailable we fall back to "sdpa" (which already
    dispatches to fused/flash kernels via PyTorch).
  * LoRA targets the attention projections q/k/v/o. Not every layer necessarily
    exposes those names, so `summarize_lora_targets` logs the actual coverage.
"""

from __future__ import annotations

import logging

import torch
from peft import LoraConfig as PeftLoraConfig
from peft import TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import Config

log = logging.getLogger(__name__)

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_tokenizer(cfg: Config) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(cfg.model.path)
    # Base model (no chat template): attach the paper's ChatML + retarget EOS.
    if cfg.model.chat_template == "chatml":
        from .chatml import attach_chatml

        attach_chatml(tok)
    # Qwen3.5 ships a pad token (<|endoftext|>); guard anyway.
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(cfg: Config):
    dtype = _DTYPES[cfg.model.dtype]
    requested = cfg.model.attn_implementation

    def _load(impl: str):
        return AutoModelForCausalLM.from_pretrained(
            cfg.model.path,
            dtype=dtype,
            attn_implementation=impl,
        )

    try:
        model = _load(requested)
        log.info("Loaded model with attn_implementation=%s", requested)
    except (ImportError, ValueError, RuntimeError) as e:
        if requested == "sdpa":
            raise
        log.warning(
            "attn_implementation=%s unavailable (%s); falling back to 'sdpa'.",
            requested,
            e,
        )
        model = _load("sdpa")

    model.config.use_cache = False
    return model


def summarize_lora_targets(model, target_modules: list[str]) -> dict:
    """Report which Linear modules / transformer layers the LoRA targets hit.

    Logged before wrapping so we can confirm every text layer is adapted on this
    hybrid architecture (linear-attn vs full-attn layers expose different names).
    """
    import re

    counts = {t: 0 for t in target_modules}
    layers_covered: set[int] = set()
    matched_names: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        last = name.split(".")[-1]
        if last in target_modules:
            counts[last] += 1
            matched_names.append(name)
            m = re.search(r"\.layers\.(\d+)\.", name)
            if m:
                layers_covered.add(int(m.group(1)))

    log.info("LoRA matched %d Linear modules across %d transformer layers (%s..%s)",
             len(matched_names), len(layers_covered),
             min(layers_covered) if layers_covered else "-",
             max(layers_covered) if layers_covered else "-")
    log.info("LoRA matched modules per name: %s",
             {k: v for k, v in counts.items() if v})
    zero = [k for k, v in counts.items() if v == 0]
    if zero:
        log.warning("target_modules with no matches (ignored): %s", zero)
    if not matched_names:
        raise RuntimeError(
            f"No Linear modules matched target_modules={target_modules}. "
            "Inspect model.named_modules() and adjust the target names."
        )
    return {"counts": counts, "layers_covered": sorted(layers_covered),
            "n_matched": len(matched_names)}


def add_lora(model, cfg: Config):
    summarize_lora_targets(model, cfg.lora.target_modules)

    modules_to_save = list(getattr(cfg.lora, "modules_to_save", []) or [])

    # Untie lm_head from embed_tokens BEFORE PEFT wraps it. With
    # tie_word_embeddings=True the two are the SAME tensor, so leaving the tie in
    # place means either (a) transformers re-ties on save and silently throws away
    # the trained head, or (b) every output-side gradient also rewrites the input
    # embeddings. Cloning the weight makes the head an independent parameter, which
    # is what "train the output layer" is supposed to mean.
    if "lm_head" in modules_to_save and getattr(model.config, "tie_word_embeddings", False):
        import torch
        head = model.get_output_embeddings()
        if head is not None:
            head.weight = torch.nn.Parameter(head.weight.detach().clone())
            model.config.tie_word_embeddings = False
            if hasattr(model, "generation_config"):
                model.generation_config.tie_word_embeddings = False
            log.info("Untied lm_head from embed_tokens (tie_word_embeddings -> False) "
                     "so modules_to_save=['lm_head'] trains a real output layer.")

    peft_cfg = PeftLoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias=cfg.lora.bias,
        modules_to_save=modules_to_save or None,
        task_type=TaskType.CAUSAL_LM,
    )
    if modules_to_save:
        log.info("modules_to_save (trained in full, saved per checkpoint): %s",
                 modules_to_save)
    model = get_peft_model(model, peft_cfg)

    if cfg.train.gradient_checkpointing:
        # Required so gradients flow into the (frozen) input embeddings under
        # gradient checkpointing + PEFT.
        model.enable_input_require_grads()

    model.print_trainable_parameters()
    return model
