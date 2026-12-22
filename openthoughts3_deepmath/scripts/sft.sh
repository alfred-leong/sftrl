#!/usr/bin/env bash
# Full fine-tuning SFT on data/sft (400K OpenThoughts3 rows) with verl.
#
#   GPUS=0,1,2,3,4,5,6,7 scripts/sft.sh <model> [extra hydra overrides...]
#
# Hyperparameters follow tinker-cookbook's distillation SFT recipe
# (recipes/distillation/off_policy_reasoning.py + supervised/train.py, commit 1c03a20):
#   full fine-tuning (fp32 master weights, bf16 compute)
#   batch 128 sequences, peak lr 1e-4 (the recipe's full fine-tuning rate; 1e-3 is its LoRA
#   rate)
#   + this study's schedule, not the recipe's linear decay: linear warmup over the first 5% of
#     steps (312), then cosine decay to 0 at the last step. Without warmup the first Adam updates
#     moved every weight by ~lr and the loss diverged (val loss 1.5 -> 8.3 -> 15 in a batch-128 test)
#   Adam beta1 0.9, beta2 0.95, eps 1e-8, no weight decay, no gradient clipping
#   max_length 16384 (longer sequences are cut), loss on the assistant response only
# plus this study's schedule: 2 epochs (6,250 steps), a checkpoint every 0.25 epoch (steps 782,
# 1563, 2344, 3125, 3907, 4688, 5469, 6250), val/loss on data/validation (200 rows, also per
# domain) every 100 steps (12,800 examples; 62 times, plus the last step).
#
# Output: checkpoints/sft/<model>/global_step_<N>/  (export with scripts/merge.sh sft)
#         checkpoints/sft/<model>/metrics_<time>.jsonl
# Checkpoints are the full FSDP training state (fp32 weights + Adam moments, ~12 bytes per
# parameter: ~48 GB for a 4B model, ~96 GB for 8B), so a run can resume from any of them.
# Re-running the same command resumes from the latest checkpoint.
#
# GPU count must divide 128 (batch) and 200 (validation set): 1, 2, 4 or 8. Weights, gradients
# and Adam state (~16 bytes per parameter in GPU memory: the checkpoint's 12 plus 4 for the
# gradients) are sharded across the GPUs.
# MAX_TOKENS_PER_GPU (default 32768) sets the micro-batch token budget; it must be >= 16384,
# and lowering it to 16384 reduces activation memory if a run does not fit.
set -euo pipefail
source "$(dirname "$0")/models.sh"

MODEL=${1:?usage: GPUS=.. $0 <model> [hydra overrides...]}
shift
resolve_model "$MODEL"
GPUS=${GPUS:?set GPUS, e.g. GPUS=0,1,2,3,4,5,6,7}
NGPU=$(gpu_count "$GPUS")
OUT=$CKPT_ROOT/sft/$MODEL
mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES=$GPUS
export PATH=$VERL_ENV/bin:$PATH   # ninja etc. for vLLM/flashinfer kernel builds
export VERL_FILE_LOGGER_PATH=$OUT/metrics_$(date +%Y%m%d-%H%M%S).jsonl
cd "$VERL_DIR"
"$VERL_ENV/bin/torchrun" --standalone --nnodes=1 --nproc_per_node="$NGPU" -m verl.trainer.sft_trainer \
    data.train_files="$RUN_ROOT/data/sft/sft.parquet" \
    data.val_files="$RUN_ROOT/data/validation/validation.parquet" \
    data.custom_cls.path="$RUN_ROOT/scripts/sft_dataset.py" \
    data.custom_cls.name=OpenThoughtsSFTDataset \
    data.train_batch_size=128 \
    data.max_length=16384 \
    data.truncation=right \
    data.pad_mode=no_padding \
    data.use_dynamic_bsz=True \
    data.max_token_len_per_gpu="${MAX_TOKENS_PER_GPU:-32768}" \
    model.path="$MODEL_PATH" \
    model.tokenizer_path="$TEMPLATE_PATH" \
    model.lora_rank=0 \
    model.enable_gradient_checkpointing=True \
    model.use_remove_padding=True \
    optim.lr=1e-4 \
    optim.lr_scheduler_type=cosine \
    optim.lr_warmup_steps_ratio=0.05 \
    'optim.betas=[0.9,0.95]' \
    optim.weight_decay=0.0 \
    optim.clip_grad=1e9 \
    trainer.total_epochs=2 \
    +trainer.save_every_epochs=0.25 \
    trainer.save_freq=-1 \
    trainer.test_freq=100 \
    trainer.default_local_dir="$OUT" \
    trainer.project_name=openthoughts-sft \
    trainer.experiment_name="$MODEL" \
    "trainer.logger=${LOGGER:-[console,file]}" \
    trainer.seed=0 \
    trainer.n_gpus_per_node="$NGPU" \
    trainer.resume_mode=auto \
    "$@"
