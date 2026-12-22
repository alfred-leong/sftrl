"""Typed configuration for the GRPO (RL) pipeline.

Kept separate from the SFT ``config.py`` (which the completed SFT runs depend on)
but reuses its dataclasses (``ModelConfig``/``LoraConfig``/``TrackingConfig``/
``OutputConfig``) and the same ``defaults:`` deep-merge machinery. A per-seed RL
config carries only its overrides on top of ``configs/rl/base.yaml``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

# Reuse the SFT config building blocks + the YAML load/merge implementation so
# there is exactly one merge code path across the repo.
from ..config import (  # noqa: F401
    LoraConfig,
    ModelConfig,
    OutputConfig,
    TrackingConfig,
    _from_dict,
    _load_raw,
    dump_config,  # re-exported for train_grpo / eval reuse
)


@dataclass
class RLDataConfig:
    """Where the prepared RL datasets live + mixture/holdout knobs (see rl/data.py)."""

    rl_data_dir: str = "/external2/alfred/sft2rl-transition-signal/rl_data"
    # The 4 logical sources (drive reward routing + per-source metrics).
    sources: list[str] = field(
        default_factory=lambda: ["code", "math_dapo", "math_deepscaler", "ifeval"]
    )
    # Per-source caps to balance the training mixture; null -> use all available.
    max_train_per_source: Optional[int] = 20000
    # Per-source TRAIN upsampling: {source: target_count}. If a source has fewer
    # unique train prompts than target, its rows are tiled (repeated, cycling) up to
    # target so the mixture gives it more gradient. val is never upsampled. Applied
    # after cap+split. e.g. {"ifeval": 1000} lifts IFEval's 341 prompts to 1000.
    upsample_per_source: Optional[dict] = None
    # Held-out prompts per source (single mixed val set carrying `source`).
    val_per_source: int = 200
    # Cap on how many val prompts EVAL actually rolls out (0 = all of them). This is
    # deliberately separate from val_per_source, which fixes the train/val SPLIT --
    # shrinking that would move held-out prompts into train and change the experiment.
    # At max_completion_length 8192 an eval pass is expensive: 200 prompts x
    # num_generations_eval 4 = 800 completions, and the eval batch is far narrower than
    # the training generation batch, so a full pass measured ~110 min against ~170 s
    # per training step. Subsetting is deterministic (first N of the shuffled val set),
    # so every dose and arm evaluates on exactly the same prompts.
    eval_max_prompts: int = 0
    # Drop prompts whose templated length exceeds this (keeps rollouts bounded).
    max_prompt_tokens: int = 1024
    # DeepCoder configs to include (codeforces is test-split-only -> excluded).
    deepcoder_configs: list[str] = field(
        default_factory=lambda: ["primeintellect", "taco", "lcbv5"]
    )
    # Initially restrict code problems to stdin/stdout (drop functional/func_name
    # ones); the sandbox grows to call-based later. Logged count of drops.
    code_stdin_only: bool = True
    split_seed: int = 42


@dataclass
class GRPOSettings:
    """Maps onto trl ``GRPOConfig`` + ``TrainingArguments`` fields."""

    seed: int = 1
    # --- generation / rollout ---
    num_generations: int = 8
    num_generations_eval: Optional[int] = None  # null -> same as num_generations
    max_completion_length: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    # Passed to tokenizer.apply_chat_template for BOTH rollouts and the prompt-length
    # filter. Qwen3's template only injects the empty `<think>\n\n</think>` block when
    # enable_thinking is FALSE; leaving it undefined turns thinking ON, so the pre-SFT
    # base reasons until it hits max_completion_length and never emits an answer, while
    # the SFT'd checkpoints (trained with the empty block) answer directly. Setting
    # {"enable_thinking": false} puts every checkpoint in the same output format so the
    # sweep measures SFT capability, not thinking-mode truncation.
    chat_template_kwargs: Optional[dict] = None
    # --- optimization ---
    learning_rate: float = 1.0e-6
    lr_scheduler_type: str = "constant_with_warmup"
    warmup_ratio: float = 0.0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch_fused"
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    per_device_eval_batch_size: int = 8
    num_train_epochs: float = 1.0
    max_steps: int = -1
    # --- GRPO / RL objective ---
    beta: float = 0.0  # KL coeff; 0 -> no reference model (disable-adapter = merged-SFT)
    epsilon: float = 0.2
    epsilon_high: Optional[float] = None
    loss_type: str = "dapo"  # trl default; "grpo"/"bnpo" also valid
    scale_rewards: str = "group"
    reward_weights: Optional[list[float]] = None  # order: [math, code, ifeval]; null -> all 1.0
    mask_truncated_completions: bool = False
    # --- vLLM (colocate); flipped to use_vllm=False if vLLM can't serve the model ---
    use_vllm: bool = True
    # vLLM can't load our merged TEXT checkpoint (keys model.language_model.*) via its
    # text class, but it loads the ORIGINAL multimodal base fine (same text keys + vision).
    # Point vLLM init here; trl's sync_weights then overwrites the text weights with the
    # live policy (names match). null -> use model.path.
    vllm_init_model: Optional[str] = None
    vllm_mode: str = "colocate"
    vllm_gpu_memory_utilization: float = 0.4
    vllm_tensor_parallel_size: int = 1
    vllm_max_model_len: Optional[int] = None
    # --- cadence / misc ---
    logging_steps: int = 1
    eval_strategy: str = "steps"
    eval_steps: int = 25
    save_steps: int = 50
    save_total_limit: Optional[int] = None
    gradient_checkpointing: bool = True
    bf16: bool = True
    dataloader_num_workers: int = 4
    # Extra diversity signal (distinct-n across the G generations) via log_metric.
    log_diversity: bool = True


@dataclass
class RLConfig:
    # `model.path` is the MERGED-SFT policy dir (e.g. merged/seed1-sft), not the
    # raw base — GRPOTrainer needs a plain base + fresh LoRA via peft_config.
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    data: RLDataConfig = field(default_factory=RLDataConfig)
    grpo: GRPOSettings = field(default_factory=GRPOSettings)
    tracking: TrackingConfig = field(
        default_factory=lambda: TrackingConfig(project="sft2rl-qwen3.5-4b-rl")
    )
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(
            root="/external2/alfred/sft2rl-transition-signal/runs_rl"
        )
    )


def load_rl_config(path: str) -> RLConfig:
    return _from_dict(RLConfig, _load_raw(path))


def merged_dir(root_runs: str, name: str) -> str:
    """Standard location for merged model dirs (sibling of runs_rl)."""
    base = os.path.dirname(root_runs.rstrip("/"))
    return os.path.join(base, "merged", name)
