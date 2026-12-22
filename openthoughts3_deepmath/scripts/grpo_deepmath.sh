#!/usr/bin/env bash
# LoRA GRPO on a 20K subset of DeepMath-103K (data/deepmath/grpo_deepmath_20k.parquet, built by
# scripts/build_deepmath_data.py)
# with verl: scripts/grpo.sh with the changes below, taken from DeepMath-1.5B
# (zwhe99/DeepMath scripts/train/deepmath-1.5b.sh, the paper's RL-from-a-distilled-model run).
#
#   GPUS=0,1,2,3 scripts/grpo_deepmath.sh <model> <sft_step|base> [extra hydra overrides...]
#
# Changes from scripts/grpo.sh:
#   data          20,000 questions from DeepMath-103K, stratified by difficulty (each level keeps
#                 its share), after dropping rows that overlap the eval sets; the same
#                 " Write your answer in \boxed{} format." suffix
#   lr            1e-5 (was 1e-4). LoRA's best lr is ~10x full fine-tuning's, so this is about
#                 DeepMath-1.5B's 1e-6 full-model lr; 1e-4 had nothing holding back updates
#   grad clip     max norm 5.0, as DeepMath-1.5B (was none)
#   weight decay  0.01, verl's AdamW default that DeepMath-1.5B ran with (was 0)
#   temperature   0.7, to match scripts/eval.sh (was 1.0; DeepMath-1.5B samples and evals at 0.6)
#   rollouts      ROLLOUTS per prompt, default 8 (was 4; DeepMath-1.5B 16): fewer groups whose
#                 rollouts all score the same and so give no gradient. 128 prompts x 8 = 1024
#                 rollouts per step, about twice grpo.sh's generation time
#   advantage     (reward - group mean) / group std (was no std), as DeepMath-1.5B
#   reward        +1 correct / -1 otherwise, with DAPO's soft overlong penalty over the last 4096
#                 tokens before the cap (scripts/deepmath_reward.py; was 1 / 0 with -0.1 for a
#                 bad format)
# Unchanged: LoRA rank 128 / alpha 32, prompts <= 1024 tokens, prompt + response <= 32768 tokens,
# token-mean importance-sampling REINFORCE loss (no ratio clipping, no KL), one optimizer step
# per batch, constant lr, a checkpoint every 25 steps.
# Length: 100 steps (12,800 of the 20,000 questions; one epoch would be 156 steps), checkpoints at
# steps 25, 50, 75 and 100.
# Not adopted from DeepMath-1.5B: PPO ratio clipping, KL loss 1e-3, two updates per step, and
# DAPO group filtering (dropping groups whose rollouts all score the same, refilling from extra
# generations; verl's v1 replay buffer supports it, at more generation per step).
#
# Output: checkpoints/grpo_deepmath/<model>/<sft_step|base>/global_step_<N>/
# Checkpoints hold the LoRA adapter + optimizer state only (the base weights are not
# re-saved). Re-running the same command resumes from the latest checkpoint.
# MAX_TOKENS_PER_GPU (default 33792) sets the micro-batch token budget; it must be >= 33792
# (prompt + response padded width, 1024 + 32768).
set -euo pipefail
source "$(dirname "$0")/models.sh"

MODEL=${1:?usage: GPUS=.. $0 <model> <sft_step|base> [hydra overrides...]}
INIT=${2:?usage: GPUS=.. $0 <model> <sft_step|base> [hydra overrides...]}
shift 2
resolve_model "$MODEL"
if [ "$INIT" = base ]; then
    # The model's weights with its training template's tokenizer and stop tokens.
    INIT_PATH=$CKPT_ROOT/model_views/$MODEL
    make_model_view "$INIT_PATH"
else
    INIT_PATH=$CKPT_ROOT/sft/$MODEL/hf/global_step_$INIT
    [ -d "$INIT_PATH" ] || { echo "$INIT_PATH missing: run scripts/merge.sh sft $MODEL $INIT first" >&2; exit 1; }
fi
GPUS=${GPUS:?set GPUS, e.g. GPUS=0,1,2,3,4,5,6,7}
NGPU=$(gpu_count "$GPUS")
OUT=$CKPT_ROOT/grpo_deepmath/$MODEL/$INIT
DATA=$RUN_ROOT/data/deepmath/grpo_deepmath_20k.parquet
mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES=$GPUS
export PATH=$VERL_ENV/bin:$PATH   # ninja etc. for vLLM/flashinfer kernel builds
export VERL_FILE_LOGGER_PATH=$OUT/metrics_$(date +%Y%m%d-%H%M%S).jsonl
cd "$VERL_DIR"
"$VERL_ENV/bin/python" -m verl.trainer.main_ppo \
    data.train_files="$DATA" \
    data.val_files="$DATA" \
    data.val_max_samples=8 \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=32768 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.shuffle=True \
    data.seed=0 \
    actor_rollout_ref.model.path="$INIT_PATH" \
    actor_rollout_ref.model.lora_rank=128 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0 \
    'actor_rollout_ref.actor.optim.betas=[0.9,0.95]' \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.optim.clip_grad=5.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKENS_PER_GPU:-33792}" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=True \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=reinforce \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=token \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold=1e9 \
    ++actor_rollout_ref.actor.checkpoint.save_lora_only=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n="${ROLLOUTS:-8}" \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM:-0.6}" \
    actor_rollout_ref.rollout.max_model_len=32768 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=True \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.bypass_mode=True \
    algorithm.rollout_correction.loss_type=reinforce \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=1e9 \
    reward.reward_manager.source=importlib \
    reward.reward_manager.name=DeepMathRewardManager \
    reward.reward_manager.module.path="$RUN_ROOT/scripts/deepmath_reward.py" \
    trainer.total_epochs=1 \
    trainer.total_training_steps=100 \
    trainer.save_freq=25 \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    trainer.default_local_dir="$OUT" \
    trainer.project_name=deepmath-grpo \
    trainer.experiment_name="$MODEL-$INIT" \
    "trainer.logger=${LOGGER:-[console,file]}" \
    trainer.n_gpus_per_node="$NGPU" \
    trainer.nnodes=1 \
    trainer.resume_mode=auto \
    "$@"
