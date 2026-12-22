"""SFT training entrypoint.

    accelerate launch --config_file configs/accelerate/ddp.yaml \
        -m sft2rl.train --config configs/sft/seed1.yaml

Loads the pre-tokenized split, wraps Qwen3.5-4B with LoRA, and trains one epoch
with checkpoint + per-source validation every 10M tokens.
"""

from __future__ import annotations

import argparse
import json
import logging
import os

from datasets import load_from_disk
from transformers import DataCollatorForSeq2Seq, TrainingArguments, set_seed

from .callbacks import TokenIntervalCallback
from .config import dump_config, load_config
from .modeling import add_lora, load_model, load_tokenizer
from .tracking import TrackioCallback, init_tracking
from .trainer import TokenCountingTrainer

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("sft2rl.train")


def build_per_source_val(val_ds, cfg):
    """Per-source val subsets + overall-loss weights.

    The overall validation loss is a *stratified* (mixture-proportional) average:
    each source is weighted by its share of the **training** label tokens (read from
    train_stats.json), NOT by how many val examples it has. This keeps the overall
    faithful to the real data mixture even though we evaluate a balanced subset per
    source.
    """
    train_stats_path = os.path.join(cfg.data.tokenized_dir, "train_stats.json")
    with open(train_stats_path) as f:
        train_stats = json.load(f)  # {full_source: {examples, input_tokens, label_tokens}}

    sources = sorted(set(val_ds[cfg.data.source_column]))
    per_source, weights = {}, {}
    for s in sources:
        sub = val_ds.filter(
            lambda src, _s=s: src == _s,
            input_columns=[cfg.data.source_column],
        )
        if cfg.eval.max_samples_per_source:
            n = min(len(sub), cfg.eval.max_samples_per_source)
            sub = sub.select(range(n))
        short = s.split("/")[-1]
        per_source[short] = sub
        # Mixture weight = this source's training label-token count.
        weights[short] = float(train_stats[s]["label_tokens"])
    return per_source, weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume_from_checkpoint", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="SECTION.KEY=VALUE",
                    help="override a config field, e.g. "
                         "--set train.gradient_accumulation_steps=8. Repeatable. Exists "
                         "so a launch can adapt to whatever GPU count is free on this "
                         "shared box without editing (and desyncing) the arm configs.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for ov in args.overrides:
        path, _, raw = ov.partition("=")
        section, _, key = path.partition(".")
        if not key or not hasattr(cfg, section) or not hasattr(getattr(cfg, section), key):
            raise SystemExit(f"--set {ov}: no such config field '{path}'")
        current = getattr(getattr(cfg, section), key)
        try:
            value = type(current)(raw) if current is not None else json.loads(raw)
        except (TypeError, ValueError):
            value = raw
        setattr(getattr(cfg, section), key, value)
        log.info("override %s: %r -> %r", path, current, value)
    seed = cfg.train.seed
    set_seed(seed)

    output_dir = cfg.output.run_dir(seed)
    os.makedirs(output_dir, exist_ok=True)

    # Model + LoRA
    tokenizer = load_tokenizer(cfg)
    model = load_model(cfg)
    model = add_lora(model, cfg)

    # Data (pre-tokenized: input_ids, labels, source, length, n_label_tokens)
    train_ds = load_from_disk(os.path.join(cfg.data.tokenized_dir, "train"))
    val_ds = load_from_disk(os.path.join(cfg.data.tokenized_dir, "val"))
    log.info("train=%d  val=%d", len(train_ds), len(val_ds))
    per_source_val, source_weights = build_per_source_val(val_ds, cfg)
    log.info("per-source val subsets: %s",
             {k: len(v) for k, v in per_source_val.items()})

    collator = DataCollatorForSeq2Seq(
        tokenizer, label_pad_token_id=-100, padding="longest", pad_to_multiple_of=8
    )

    targs = TrainingArguments(
        output_dir=output_dir,
        seed=seed,
        data_seed=seed,
        num_train_epochs=cfg.train.num_train_epochs,
        max_steps=cfg.train.max_steps if cfg.train.max_steps and cfg.train.max_steps > 0 else -1,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.eval.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        learning_rate=cfg.train.learning_rate,
        lr_scheduler_type=cfg.train.lr_scheduler_type,
        warmup_ratio=cfg.train.warmup_ratio,
        weight_decay=cfg.train.weight_decay,
        max_grad_norm=cfg.train.max_grad_norm,
        optim=cfg.train.optim,
        bf16=cfg.train.bf16,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        train_sampling_strategy=("group_by_length" if cfg.train.group_by_length else "random"),
        length_column_name="length",
        dataloader_num_workers=cfg.train.dataloader_num_workers,
        logging_strategy="steps",
        logging_steps=cfg.train.logging_steps,
        save_strategy="no",   # callback-driven (token intervals)
        eval_strategy="no",   # callback-driven (token intervals)
        save_total_limit=None,
        report_to=[],         # tracking handled by our TrackioCallback
        ddp_find_unused_parameters=False,
        remove_unused_columns=True,
    )

    # The effective global batch is per_device * grad_accum * num_processes, and
    # num_processes comes from the ACCELERATE config -- not from this YAML. Study D
    # silently trained at 12 instead of 16 because it was launched on 3 GPUs rather
    # than 4, and nothing detected it. Log it always; abort when the config says
    # what it should be and reality disagrees.
    global_batch = (cfg.train.per_device_train_batch_size
                    * cfg.train.gradient_accumulation_steps
                    * targs.world_size)
    log.info("effective global batch = %d x %d x %d(world) = %d",
             cfg.train.per_device_train_batch_size,
             cfg.train.gradient_accumulation_steps, targs.world_size, global_batch)
    expected = cfg.train.expected_global_batch
    if expected is not None and global_batch != expected:
        raise SystemExit(
            f"effective global batch {global_batch} != expected {expected}. "
            f"per_device={cfg.train.per_device_train_batch_size} "
            f"grad_accum={cfg.train.gradient_accumulation_steps} "
            f"world_size={targs.world_size}. Fix CUDA_VISIBLE_DEVICES / ACCEL_CONFIG "
            f"(they must agree) or grad_accum before training."
        )

    trainer = TokenCountingTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=None,
        data_collator=collator,
        processing_class=tokenizer,
        count_tokens="input",
        per_source_val=per_source_val,
        source_weights=source_weights,
    )

    # Tracking + token-interval cadence
    # Use accelerator.is_main_process (reliable across ranks) rather than the
    # Trainer.is_world_process_zero property, which can read True on all ranks
    # before train() starts under DDP.
    init_tracking(cfg, seed, trainer.accelerator.is_main_process)
    tracking_cb = TrackioCallback(enabled=cfg.tracking.enabled)
    trainer.add_callback(tracking_cb)
    trainer.add_callback(
        TokenIntervalCallback(trainer, cfg.eval.token_interval, output_dir)
    )

    # Provenance
    if trainer.accelerator.is_main_process:
        with open(os.path.join(output_dir, "resolved_config.json"), "w") as f:
            json.dump(dump_config(cfg), f, indent=2)

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Final checkpoint + eval (training rarely ends exactly on a 10M boundary).
    final_dir = os.path.join(output_dir, "checkpoint-final")
    trainer.save_model(final_dir)
    trainer.save_state()
    final_metrics = trainer.evaluate()
    if trainer.accelerator.is_main_process:
        with open(os.path.join(output_dir, "final_metrics.json"), "w") as f:
            json.dump({"tokens_seen": trainer.tokens_seen, "metrics": final_metrics},
                      f, indent=2)
        log.info("Done. tokens_seen=%d  final overall val loss=%.4f",
                 trainer.tokens_seen, final_metrics.get("eval_loss", float("nan")))

    # Close the trackio run last, after the final post-training eval has logged.
    if trainer.accelerator.is_main_process:
        tracking_cb.finish()


if __name__ == "__main__":
    main()
