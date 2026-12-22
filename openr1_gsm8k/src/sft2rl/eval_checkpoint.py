"""Standalone per-source + overall validation eval of a trained LoRA checkpoint.

Recomputes exactly what the in-training evaluate() does (per-source val loss for
every source + the token-weighted overall), but for an arbitrary saved adapter —
e.g. to fill in the exact final-step numbers when the in-run final eval was lost.

    accelerate launch --config_file configs/accelerate/ddp.yaml \
        -m sft2rl.eval_checkpoint \
        --config configs/sft/seed1.yaml \
        --checkpoint /external2/.../runs/seed1/checkpoint-final \
        --output    /external2/.../runs/seed1/final_metrics.json

No trackio. Writes {tokens_seen?, metrics, checkpoint, eval_step} to --output.
"""

from __future__ import annotations

import argparse
import json
import logging
import os

from datasets import load_from_disk
from peft import PeftModel
from transformers import DataCollatorForSeq2Seq, TrainingArguments, set_seed

from .config import load_config
from .modeling import load_model, load_tokenizer
from .train import build_per_source_val
from .trainer import TokenCountingTrainer

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("sft2rl.eval_checkpoint")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True,
                    help="dir with adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--output", required=True, help="path to write metrics json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.train.seed)

    tokenizer = load_tokenizer(cfg)
    base = load_model(cfg)
    # Load the trained adapter on top of the frozen base (eval only).
    model = PeftModel.from_pretrained(base, args.checkpoint)
    model.eval()

    val_ds = load_from_disk(os.path.join(cfg.data.tokenized_dir, "val"))
    per_source_val, source_weights = build_per_source_val(val_ds, cfg)
    log.info("per-source val subsets: %s",
             {k: len(v) for k, v in per_source_val.items()})

    collator = DataCollatorForSeq2Seq(
        tokenizer, label_pad_token_id=-100, padding="longest", pad_to_multiple_of=8
    )

    # evaluate() appends a side-effect val_metrics.jsonl to output_dir; send it to
    # a throwaway dir so we don't pollute the run's real validation curve.
    eval_tmp = os.path.join(
        os.path.dirname(os.path.abspath(args.output)) or ".", "_eval_tmp"
    )
    os.makedirs(eval_tmp, exist_ok=True)
    targs = TrainingArguments(
        output_dir=eval_tmp,
        per_device_eval_batch_size=cfg.eval.per_device_eval_batch_size,
        bf16=cfg.train.bf16,
        report_to=[],
        remove_unused_columns=True,
        eval_strategy="no",
        save_strategy="no",
        ddp_find_unused_parameters=False,
    )

    trainer = TokenCountingTrainer(
        model=model,
        args=targs,
        train_dataset=None,
        eval_dataset=None,
        data_collator=collator,
        processing_class=tokenizer,
        count_tokens="input",
        per_source_val=per_source_val,
        source_weights=source_weights,
    )

    # Loop-driven path: per-source evals + token-weighted overall (writes
    # val_metrics.jsonl in output_dir as a side effect, harmless).
    metrics = trainer.evaluate()

    if trainer.accelerator.is_main_process:
        out = {
            "checkpoint": os.path.abspath(args.checkpoint),
            "metrics": metrics,
            "note": "Exact eval of the saved adapter via eval_checkpoint.py.",
        }
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        log.info("Wrote %s : overall val loss=%.4f",
                 args.output, metrics.get("eval_loss", float("nan")))


if __name__ == "__main__":
    main()
