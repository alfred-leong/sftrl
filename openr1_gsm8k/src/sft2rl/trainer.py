"""Trainer subclass that drives token-based checkpointing and per-source eval.

`TokenCountingTrainer`:
  * counts non-pad **input** tokens (or completion tokens) seen across all ranks,
    exposed as ``self.tokens_seen`` (identical on every rank);
  * injects ``tokens_seen`` into every logged record (so trackio can plot any
    metric against tokens);
  * overrides ``evaluate()`` so the loop-driven evaluation computes a loss for
    every data source plus a token-weighted overall loss.

The 10M-token cadence itself is set by `TokenIntervalCallback` (callbacks.py),
which flips ``control.should_evaluate`` / ``control.should_save``.
"""

from __future__ import annotations

import json
import logging
import os

import torch
import torch.distributed as dist
from transformers import Trainer
from transformers.trainer_pt_utils import LengthGroupedSampler

from .sources import short_label

log = logging.getLogger(__name__)


class TokenCountingTrainer(Trainer):
    def __init__(self, *args, count_tokens: str = "input", per_source_val=None,
                 source_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert count_tokens in ("input", "completion")
        self.count_tokens = count_tokens
        self.tokens_seen = 0
        # {short_source_name: tokenized val subset}
        self._per_source_val = per_source_val or {}
        # {short_source_name: float weight (label-token count)} for the overall mean
        self._source_weights = source_weights or {}

    # -- length-grouped sampler --------------------------------------------- #
    def _get_train_sampler(self, train_dataset=None):
        # Trainer strips the "length" column (remove_unused_columns) before its
        # own _get_train_sampler reads it, which makes LengthGroupedSampler
        # recompute lengths by iterating the whole dataset (a multi-minute hang
        # at 740k rows). Build the sampler ourselves with lengths read directly
        # from the original dataset's precomputed "length" column.
        if self.args.train_sampling_strategy != "group_by_length":
            return super()._get_train_sampler(train_dataset)
        ds = train_dataset if train_dataset is not None else self.train_dataset
        lengths = list(self.train_dataset["length"])
        model_input_name = (
            self.processing_class.model_input_names[0]
            if self.processing_class is not None else None
        )
        return LengthGroupedSampler(
            self.args.train_batch_size * self.args.gradient_accumulation_steps,
            dataset=ds,
            lengths=lengths,
            model_input_name=model_input_name,
        )

    # -- token accounting ---------------------------------------------------- #
    def _count_batch_tokens(self, inputs) -> int:
        if self.count_tokens == "completion" and "labels" in inputs:
            local = (inputs["labels"] != -100).sum()
        else:
            local = inputs["attention_mask"].sum()
        local = local.to(self.args.device, dtype=torch.long)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(local, op=dist.ReduceOp.SUM)
        return int(local.item())

    def training_step(self, model, inputs, num_items_in_batch=None):
        # Called once per micro-batch (including grad-accum steps), so summing
        # here yields total tokens processed.
        self.tokens_seen += self._count_batch_tokens(inputs)
        return super().training_step(model, inputs, num_items_in_batch)

    # -- logging ------------------------------------------------------------- #
    def log(self, logs, start_time=None):
        logs = {**logs, "tokens_seen": self.tokens_seen}
        try:
            return super().log(logs, start_time)
        except TypeError:  # older signature
            return super().log(logs)

    # -- evaluation ---------------------------------------------------------- #
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # Internal per-source call (eval_dataset explicitly provided) -> default path.
        if eval_dataset is not None:
            return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)

        # Release cached training blocks so the eval forward (large fp32 logit
        # tensors over the 248k vocab) has room.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Loop-driven call: evaluate every source, then a token-weighted overall.
        all_metrics: dict[str, float] = {}
        per_source_loss: dict[str, float] = {}
        for short, subset in self._per_source_val.items():
            # Log under a short, vega-safe label: dotted names break Vega-Lite
            # (it reads "." as a nested-field accessor) and very long names fail
            # to render at all. Full source name is kept in per_source_loss below.
            safe = short_label(short)
            m = super().evaluate(
                subset, ignore_keys=ignore_keys, metric_key_prefix=f"val_{safe}"
            )
            key = f"val_{safe}_loss"
            if key in m:
                per_source_loss[short] = m[key]  # keep original name in our records
            all_metrics.update(m)

        # Token-weighted overall (weights = per-source label-token counts).
        num = sum(per_source_loss[s] * self._source_weights.get(s, 1.0)
                  for s in per_source_loss)
        den = sum(self._source_weights.get(s, 1.0) for s in per_source_loss)
        overall = (num / den) if den else float("nan")
        all_metrics["eval_loss"] = overall
        self.log({"val_overall_loss": overall})
        log.info("Validation @ %d tokens: overall=%.4f | per-source=%s",
                 self.tokens_seen, overall,
                 {s: round(v, 4) for s, v in per_source_loss.items()})

        # Persist per-source + overall val loss (robust, beyond trackio).
        # Use accelerator.is_main_process: the Trainer.is_world_process_zero
        # property can read True on every DDP rank here, which would append the
        # same record once per GPU (4x duplicate rows).
        if self.accelerator.is_main_process:
            rec = {
                "step": int(self.state.global_step),
                "tokens_seen": int(self.tokens_seen),
                "overall_loss": float(overall),
                "per_source_loss": {s: float(v) for s, v in per_source_loss.items()},
            }
            path = os.path.join(self.args.output_dir, "val_metrics.jsonl")
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return all_metrics
