"""Typed configuration for the SFT pipeline.

A YAML config may declare ``defaults: <path>`` (relative to itself) pointing at a
base config; the current file is deep-merged on top of that base. This lets the
per-seed configs (``seed1.yaml`` ...) carry only their overrides while ``base.yaml``
holds every shared hyperparameter.
"""

from __future__ import annotations

import os
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Optional

import yaml


@dataclass
class ModelConfig:
    path: str = "/external2/alfred/models/Qwen3.5-4B"
    # "flash_attention_2" (preferred) | "sdpa" (fallback) | "eager".
    attn_implementation: str = "flash_attention_2"
    dtype: str = "bfloat16"
    # None -> use the tokenizer's own chat template (instruct models). "chatml" ->
    # attach the paper's ChatML template + retarget EOS to <|im_end|> (base models,
    # which ship no template). See sft2rl.chatml.
    chat_template: Optional[str] = None


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.01
    # ALL projections on ALL 32 text layers so every layer is adapted:
    #   full-attn layers : q/k/v/o_proj
    #   linear-attn layers: in_proj_{qkv,a,b,z}, out_proj
    #   every layer's MLP : gate/up/down_proj
    # (vision tower + mtp head are not loaded by AutoModelForCausalLM, so they
    #  are not affected.)
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )
    bias: str = "none"
    # Full modules trained alongside the LoRA adapters and saved in every checkpoint.
    #
    # Studies B-D left this empty, which froze `lm_head`. That is fine for adapting
    # STYLE, but it makes the model nearly unable to start emitting a token the base
    # model never emits -- and for Qwen3-4B-Base that includes `<think>` (151667) and
    # `<|im_end|>` (151645). Measured consequence on the openr1 arm: 0/200 completions
    # contained `<think>` and terminated_frac was ~0.001-0.01 across the whole dose
    # axis, i.e. ~99% of rollouts ran to the 8192 cap. Set ["lm_head"] to let the model
    # learn to close its reasoning and stop.
    #
    # NOTE Qwen3-4B-Base has tie_word_embeddings=True, so lm_head shares storage with
    # embed_tokens. modeling.add_lora unties them before wrapping, otherwise the tie
    # would either be re-applied on save (silently discarding the trained head) or
    # would drag the input embeddings along with every output-side update.
    modules_to_save: list[str] = field(default_factory=list)


@dataclass
class DataConfig:
    # Source parquet (the already-filtered 826,972-example mixture).
    parquet_dir: str = (
        "/external2/alfred/sft2rl-transition-signal/data/"
        "tulu-3-sft-mixture-filtered/data"
    )
    # Where the shared split + tokenized arrow datasets live (large -> /external2).
    splits_dir: str = "/external2/alfred/sft2rl-transition-signal/data/splits"
    tokenized_dir: str = "/external2/alfred/sft2rl-transition-signal/data/tokenized"
    source_column: str = "source"
    messages_column: str = "messages"
    # Which paper_datasets sources to build (None -> all available). Study C is
    # instruction-only: ["instruction"]. Study B used ["math", "instruction"].
    sft_sources: Optional[list[str]] = None
    max_seq_len: int = 8192
    # "completion" -> supervise only assistant turns (default; our practice).
    # "full" -> supervise the entire rendered sequence (the paper's SFTTrainer
    # behavior, which has no completion-only collator). Toggle for paper fidelity.
    supervise: str = "completion"
    # True -> DROP examples whose rendered length exceeds max_seq_len instead of
    # truncating them. A truncated long-CoT trace loses its trailing \boxed{} answer
    # and its <|im_end|>, so it actively teaches "never stop" (see FINDINGS on the
    # termination signal). Study E (OpenR1 8192) sets this; the earlier studies keep
    # the historical truncate-and-keep behavior so they stay reproducible.
    drop_overlong: bool = False
    # Stratified split. If val_per_source > 0: hold out exactly that many examples
    # per source (equal allocation) and put the rest in train -- maximizes training
    # data and balances per-source eval. Else fall back to proportional val_fraction.
    val_per_source: int = 1000
    val_fraction: float = 0.10
    # Fixed across all seeds so every run shares one val set (and one tokenization).
    split_seed: int = 42
    num_proc: int = 64


@dataclass
class TrainConfig:
    seed: int = 1
    # effective batch = per_device * grad_accum * num_gpus = 8 * 2 * 8 = 128
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    # Guard rail for the ONE number this pipeline has silently got wrong before:
    # the effective global batch is per_device * grad_accum * num_processes, and
    # num_processes comes from the accelerate config, NOT from this file. Study D
    # ran at 12 instead of 16 purely because it was given 3 GPUs instead of 4.
    # Set this and train.py aborts on mismatch instead of quietly changing the
    # experiment. None -> no check (legacy configs).
    expected_global_batch: Optional[int] = None
    num_train_epochs: float = 1.0
    learning_rate: float = 5.0e-6
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"
    logging_steps: int = 10
    bf16: bool = True
    gradient_checkpointing: bool = True
    group_by_length: bool = True
    dataloader_num_workers: int = 8
    # Smoke-test escape hatch; null/0 -> train the full epoch.
    max_steps: int = -1


@dataclass
class EvalConfig:
    per_device_eval_batch_size: int = 8
    # Checkpoint + validation every this many (non-pad) training tokens.
    token_interval: int = 10_000_000
    # Optionally cap val examples per source for faster eval; null -> full val set.
    max_samples_per_source: Optional[int] = None


@dataclass
class TrackingConfig:
    enabled: bool = True
    backend: str = "trackio"
    project: str = "sft2rl-qwen3.5-4b"


@dataclass
class OutputConfig:
    root: str = "/external2/alfred/sft2rl-transition-signal/runs"
    run_name: Optional[str] = None  # defaults to f"seed{seed}" if unset

    def run_dir(self, seed: int) -> str:
        name = self.run_name or f"seed{seed}"
        return os.path.join(self.root, name)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


# --------------------------------------------------------------------------- #
# YAML loading / merging
# --------------------------------------------------------------------------- #
def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_raw(path: str) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    defaults = raw.pop("defaults", None)
    if defaults:
        base_path = os.path.join(os.path.dirname(os.path.abspath(path)), defaults)
        base = _load_raw(base_path)
        raw = _deep_merge(base, raw)
    return raw


def _from_dict(cls, data: dict):
    if not is_dataclass(cls):
        return data
    kwargs: dict[str, Any] = {}
    # Resolve string annotations (from `from __future__ import annotations`) to types.
    type_hints = typing.get_type_hints(cls)
    valid = {f.name for f in fields(cls)}
    for name, value in data.items():
        if name not in valid:
            raise ValueError(f"Unknown config key '{name}' for {cls.__name__}")
        field_type = type_hints.get(name)
        if is_dataclass(field_type) and isinstance(value, dict):
            kwargs[name] = _from_dict(field_type, value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str) -> Config:
    raw = _load_raw(path)
    return _from_dict(Config, raw)


def dump_config(cfg: Config) -> dict:
    """Return a plain-dict view of the config (for logging / saving alongside runs)."""
    def _to_dict(obj):
        if is_dataclass(obj):
            return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
        if isinstance(obj, list):
            return [_to_dict(x) for x in obj]
        return obj

    return _to_dict(cfg)
