"""GRPO (RL) training entry point.

    accelerate launch --config_file configs/accelerate/ddp.yaml \
        -m sft2rl.rl.train_grpo --config configs/rl/seed1.yaml [--resume_from_checkpoint DIR]

Policy = merged-SFT base (cfg.model.path) + a FRESH LoRA via peft_config (GRPOTrainer
requires a plain base, not a PeftModel). With beta=0 there is no reference model;
disabling the fresh adapter recovers the merged-SFT reference if beta>0 later.

Reward routing + per-source/diversity metrics come from sft2rl.rl.rewards. trackio
gets every scalar through our TrackioCallback (report_to is left off to avoid
double-logging). On finish, the GRPO adapter is saved and merged into a standalone
model dir for benchmarking.
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import torch
from datasets import load_from_disk
from peft import LoraConfig as PeftLoraConfig
from peft import TaskType
from transformers import AutoModelForCausalLM, set_seed
from trl import GRPOConfig, GRPOTrainer

from ..chatml import sync_model_eos
from ..config import dump_config
from ..modeling import _DTYPES, load_tokenizer
from ..tracking import TrackioCallback, init_tracking
from .config import RLConfig, load_rl_config, merged_dir
from .rewards import build_reward_funcs

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("sft2rl.rl.train_grpo")


def _register_vllm_text_arch() -> None:
    """Make vLLM serve the text-only Qwen3.5 policy.

    The merged-SFT policy is a text model (architectures=['Qwen3_5ForCausalLM'],
    model_type qwen3_5_text). vLLM 0.23 defines a text-only Qwen3_5ForCausalLM class
    but only auto-registers the multimodal Qwen3_5ForConditionalGeneration, so the
    text arch misroutes into the VL processor (TypeError on the config type). Register
    the text class explicitly before the colocate engine is built.
    """
    try:
        from vllm import ModelRegistry
        if "Qwen3_5ForCausalLM" not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(
                "Qwen3_5ForCausalLM",
                "vllm.model_executor.models.qwen3_5:Qwen3_5ForCausalLM",
            )
            log.info("Registered vLLM text arch Qwen3_5ForCausalLM")
    except Exception as e:  # noqa: BLE001
        log.warning("vLLM text-arch registration skipped: %s", e)


def build_grpo_config(cfg: RLConfig, output_dir: str) -> GRPOConfig:
    g = cfg.grpo
    return GRPOConfig(
        output_dir=output_dir,
        seed=g.seed,
        data_seed=g.seed,
        # generation / rollout
        num_generations=g.num_generations,
        num_generations_eval=g.num_generations_eval,
        max_completion_length=g.max_completion_length,
        temperature=g.temperature,
        top_p=g.top_p,
        top_k=g.top_k,
        chat_template_kwargs=g.chat_template_kwargs,
        # optimization
        learning_rate=g.learning_rate,
        lr_scheduler_type=g.lr_scheduler_type,
        warmup_ratio=g.warmup_ratio,
        weight_decay=g.weight_decay,
        max_grad_norm=g.max_grad_norm,
        optim=g.optim,
        per_device_train_batch_size=g.per_device_train_batch_size,
        gradient_accumulation_steps=g.gradient_accumulation_steps,
        per_device_eval_batch_size=g.per_device_eval_batch_size,
        num_train_epochs=g.num_train_epochs,
        max_steps=g.max_steps,
        # GRPO objective
        beta=g.beta,
        epsilon=g.epsilon,
        epsilon_high=g.epsilon_high,
        loss_type=g.loss_type,
        scale_rewards=g.scale_rewards,
        reward_weights=g.reward_weights,  # may be re-padded by build_reward_funcs; see below
        mask_truncated_completions=g.mask_truncated_completions,
        # vLLM (colocate)
        use_vllm=g.use_vllm,
        vllm_mode=g.vllm_mode,
        vllm_gpu_memory_utilization=g.vllm_gpu_memory_utilization,
        vllm_tensor_parallel_size=g.vllm_tensor_parallel_size,
        vllm_max_model_length=g.vllm_max_model_len,
        # cadence / misc
        logging_steps=g.logging_steps,
        eval_strategy=g.eval_strategy,
        eval_steps=g.eval_steps,
        save_strategy="steps",
        save_steps=g.save_steps,
        save_total_limit=g.save_total_limit,
        bf16=g.bf16,
        gradient_checkpointing=g.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=g.dataloader_num_workers,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,  # keep answer/tests/ifeval_* for reward funcs
        report_to=[],  # scalars go through TrackioCallback (no double-logging)
        log_completions=False,
    )


def _filter_long_prompts(ds, tokenizer, max_prompt_tokens, split, chat_template_kwargs=None):
    """Drop rows whose templated prompt exceeds max_prompt_tokens.

    Measures the exact string trl/vLLM will generate from (apply_chat_template with
    add_generation_prompt=True and the same chat_template_kwargs trl passes), so the
    retained prompts are guaranteed to leave room for max_completion_length within
    vllm_max_model_len.
    """
    def _ok(ex):
        enc = tokenizer.apply_chat_template(
            ex["prompt"], tokenize=True, add_generation_prompt=True,
            **(chat_template_kwargs or {}),
        )
        # transformers 5.x returns a BatchEncoding (a Mapping, NOT a dict subclass,
        # len()==#keys); older versions return a plain list of token ids.
        ids = enc if isinstance(enc, list) else enc["input_ids"]
        return len(ids) <= max_prompt_tokens

    n0 = len(ds)
    ds = ds.filter(_ok, desc=f"len-filter[{split}]")
    if len(ds) < n0:
        log.info("  %s: dropped %d/%d prompts > %d tok",
                 split, n0 - len(ds), n0, max_prompt_tokens)
    return ds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume_from_checkpoint", default=None)
    # Step-0 baseline: skip train() and evaluate the freshly loaded checkpoint as-is.
    # The fresh LoRA adapter is zero-init (B=0 -> identity), so the forward pass equals
    # the raw checkpoint (base Qwen3-4B for p00, merged-SFT for p100). Uses the identical
    # eval path (num_generations_eval) as the trained runs, so the number is directly
    # comparable to their @500..@4000 eval_reward series.
    ap.add_argument("--eval_only", action="store_true",
                    help="evaluate the loaded checkpoint at step 0 and exit (no training/merge)")
    args = ap.parse_args()

    cfg = load_rl_config(args.config)
    set_seed(cfg.grpo.seed)
    output_dir = cfg.output.run_dir(cfg.grpo.seed)
    os.makedirs(output_dir, exist_ok=True)

    # --- policy: merged-SFT base + fresh LoRA (via peft_config) ---
    tokenizer = load_tokenizer(cfg)  # uses cfg.model.path (merged-SFT dir)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.path,
        dtype=_DTYPES[cfg.model.dtype],
        attn_implementation=cfg.model.attn_implementation,
    )
    model.config.use_cache = False
    # Base-model runs: keep the in-memory model's EOS aligned with the ChatML
    # tokenizer (<|im_end|>) for the HF-generate path + training. vLLM reads EOS from
    # cfg.model.path's own config, so that dir must ALSO be ChatML+EOS-synced (built
    # via `sft2rl.merge --chat_template chatml`).
    if cfg.model.chat_template == "chatml":
        sync_model_eos(model, tokenizer)
    # vLLM init-path override: trl reads model.name_or_path (the ATTRIBUTE, decoupled
    # from config._name_or_path in transformers 5.x) to init the vLLM engine. Point it
    # at the ORIGINAL multimodal base so vLLM uses its working multimodal class (the
    # text class can't load our model.language_model.* checkpoint). trl's sync_weights
    # then overwrites the text weights with the live policy each step (names match;
    # vision weights stay at base and are unused for text-only generation).
    if cfg.grpo.use_vllm and cfg.grpo.vllm_init_model:
        model.name_or_path = cfg.grpo.vllm_init_model
        log.info("vLLM will init from %s (policy text weights synced in)",
                 cfg.grpo.vllm_init_model)
    peft_config = PeftLoraConfig(
        r=cfg.lora.r, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules, bias=cfg.lora.bias,
        task_type=TaskType.CAUSAL_LM,
    )

    # --- data ---
    rl_dir = cfg.data.rl_data_dir
    train_ds = load_from_disk(os.path.join(rl_dir, "train"))
    val_ds = load_from_disk(os.path.join(rl_dir, "val"))
    log.info("RL data (raw): train=%d val=%d", len(train_ds), len(val_ds))
    # Drop prompts longer than max_prompt_tokens. vLLM rejects any prompt that leaves
    # no room for the completion (prompt + max_completion_length > vllm_max_model_len),
    # which aborts the whole run. Filtering here (not truncating) keeps prompts intact
    # and applies IDENTICALLY across every sweep run, preserving comparability.
    ctk = cfg.grpo.chat_template_kwargs
    log.info("chat_template_kwargs: %s", ctk)
    train_ds = _filter_long_prompts(train_ds, tokenizer, cfg.data.max_prompt_tokens, "train", ctk)
    val_ds = _filter_long_prompts(val_ds, tokenizer, cfg.data.max_prompt_tokens, "val", ctk)
    # Cap the eval rollout AFTER the split and the length filter, so the train set is
    # untouched and every run evaluates the same prompts in the same order.
    n_eval_cap = getattr(cfg.data, "eval_max_prompts", 0) or 0
    if 0 < n_eval_cap < len(val_ds):
        log.info("eval_max_prompts=%d -> evaluating on %d of %d val prompts",
                 n_eval_cap, n_eval_cap, len(val_ds))
        val_ds = val_ds.select(range(n_eval_cap))
    log.info("RL data (<=%d prompt tok): train=%d val=%d",
             cfg.data.max_prompt_tokens, len(train_ds), len(val_ds))

    # --- rewards ---
    reward_funcs, reward_weights = build_reward_funcs(cfg)
    grpo_args = build_grpo_config(cfg, output_dir)
    grpo_args.reward_weights = reward_weights  # padded for the diversity hook

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    tracking_cb = TrackioCallback(enabled=cfg.tracking.enabled)
    trainer.add_callback(tracking_cb)
    if trainer.accelerator.is_main_process:
        init_tracking(cfg, cfg.grpo.seed, is_main=True)
        with open(os.path.join(output_dir, "resolved_config.json"), "w") as f:
            json.dump(dump_config(cfg), f, indent=2)

    if args.eval_only:
        log.info("EVAL-ONLY: step-0 baseline for %s (no training/merge)", cfg.model.path)
        metrics = trainer.evaluate()
        if trainer.accelerator.is_main_process:
            with open(os.path.join(output_dir, "step0_metrics.json"), "w") as f:
                json.dump({"metrics": metrics}, f, indent=2)
            log.info("Step-0 metrics: %s",
                     {k: v for k, v in metrics.items() if "reward" in k or "loss" in k})
        tracking_cb.finish()
        return

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # --- finalize: save adapter, merge to standalone model, write metrics ---
    final_adapter = os.path.join(output_dir, "checkpoint-final")
    trainer.save_model(final_adapter)
    # Eval runs ONCE, here, after the adapter is already on disk -- and it is the
    # peak-memory operation of the whole run (per_device_eval_batch_size x 8960 tokens
    # x 151,936 vocab x 4 B of fp32 logits). An earlier sweep lost four doses and ~16
    # GPU-hours to an eval OOM, so a failure here is caught rather than fatal: training
    # is already saved, final_metrics.json still gets written with the error recorded,
    # and the merge below still produces the standalone model the benchmarks need.
    try:
        metrics = trainer.evaluate()
    except Exception as e:  # noqa: BLE001 - deliberately broad; nothing here is worth aborting for
        log.exception("Final eval FAILED. Training and %s are intact; continuing to merge.",
                      final_adapter)
        metrics = {"eval_error": repr(e)}
    if trainer.accelerator.is_main_process:
        with open(os.path.join(output_dir, "final_metrics.json"), "w") as f:
            json.dump({"metrics": metrics}, f, indent=2)
        log.info("Done. final metrics: %s",
                 {k: v for k, v in metrics.items() if "reward" in k or "loss" in k})
    tracking_cb.finish()

    # Merge GRPO LoRA into the merged-SFT base -> standalone model for benchmarking.
    if trainer.accelerator.is_main_process:
        rl_name = cfg.output.run_name or f"rl-seed{cfg.grpo.seed}"
        out = merged_dir(cfg.output.root, rl_name)
        log.info("Merging GRPO adapter -> %s", out)
        _merge_adapter(cfg.model.path, final_adapter, out, cfg.model.dtype,
                       cfg.model.chat_template)


def _merge_adapter(base_path: str, adapter: str, out: str, dtype: str,
                   chat_template: str | None = None) -> None:
    from peft import PeftModel
    from transformers import AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=_DTYPES[dtype])
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    tok = AutoTokenizer.from_pretrained(adapter)
    if chat_template == "chatml":
        from ..chatml import attach_chatml
        attach_chatml(tok)
        sync_model_eos(merged, tok)
    os.makedirs(out, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    log.info("Merged RL model written to %s", out)


if __name__ == "__main__":
    main()
