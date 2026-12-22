"""Callbacks: token-interval checkpoint/eval trigger + checkpoint manifest."""

from __future__ import annotations

import json
import os

from transformers import TrainerCallback


class TokenIntervalCallback(TrainerCallback):
    """Trigger evaluation + checkpoint every ``interval`` training tokens.

    Reads the cumulative (cross-rank) token count from the trainer and flips
    ``should_evaluate`` / ``should_save`` when a 10M boundary is crossed. Also
    writes a manifest mapping each saved checkpoint to its token count.

    (Per-source / overall validation losses are written separately by the
    trainer's ``evaluate()`` override to ``val_metrics.jsonl``.)
    """

    def __init__(self, trainer, interval: int, output_dir: str):
        self.trainer = trainer
        self.interval = interval
        self.output_dir = output_dir
        self.next_threshold = interval
        self.manifest_path = os.path.join(output_dir, "manifest.json")
        self.checkpoints: list[dict] = []

    def on_step_end(self, args, state, control, **kwargs):
        tokens = self.trainer.tokens_seen
        if tokens >= self.next_threshold:
            control.should_evaluate = True
            control.should_save = True
            while self.next_threshold <= tokens:
                self.next_threshold += self.interval
        return control

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control
        self.checkpoints.append({
            "step": int(state.global_step),
            "tokens_seen": int(self.trainer.tokens_seen),
            "checkpoint": os.path.join(args.output_dir, f"checkpoint-{state.global_step}"),
        })
        with open(self.manifest_path, "w") as f:
            json.dump({"interval": self.interval, "checkpoints": self.checkpoints}, f, indent=2)
        return control
