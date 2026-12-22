#!/usr/bin/env bash
# LoRA GRPO with DAPO group filtering on the harder DeepMath-103K levels
# (data/deepmath/grpo_deepmath_hard.parquet, built by scripts/build_deepmath_hard_data.py):
# scripts/grpo_deepmath.sh with the changes below. A separate script and output directory, so
# runs of grpo_deepmath.sh are unaffected.
#
#   GPUS=0,1,2,3 scripts/grpo_deepmath_dapo.sh <model> <sft_step|base> [extra hydra overrides...]
#
# Changes from scripts/grpo_deepmath.sh:
#   data          the 32,383 DeepMath rows with difficulty >= 7 (was a 20K subset of all levels,
#                 stratified by difficulty), shuffled; the same prompt suffix and eval-set
#                 decontamination
#   lr            1e-4 (was 1e-5), as scripts/grpo.sh
#   filtering     DAPO dynamic sampling: a group whose rollouts (ROLLOUTS, default 8) all get the same
#                 correctness (reward_extra_info acc: all right or all wrong) has zero GRPO
#                 advantage, so it is dropped and replaced with fresh prompts until the batch
#                 holds 128 groups that all carry gradient (verl's V1 replay buffer; groups
#                 still in flight once the batch is full are finished and discarded)
#   logging       per step, scripts/dapo_replay_buffer.py adds training/filter_groups/
#                 drawn_prompts (groups generated), same_score_share (share of those groups
#                 filtered), all_correct_share and all_wrong_share; verl logs evicted_samples
#                 (groups filtered) and discarded_surplus_samples
# Unchanged: everything else (100 steps of 128 prompts x 8 rollouts, reward, temperature 0.7,
# grad clip 5.0, weight decay 0.01, std-normalized advantages, no KL, LoRA rank 128 / alpha 32,
# checkpoints every 25 steps).
# Data use: each step draws 128 prompts plus the ones its filtered groups are replaced with, so
# more than 12,800 over the run; the 32,383 rows last about 324 prompts a step before verl's
# dataloader starts a second pass over them.
# Time: generation grows with the filtered share (about 1 / (1 - same_score_share), plus the
# discarded surplus), so 100 steps can exceed the 3-day Slurm limit: run it in parts with
# trainer.total_training_steps=<N> and re-run without it to resume from the latest checkpoint.
#
# Output: checkpoints/$STAGE/<model>/<sft_step|base>/global_step_<N>/ (STAGE default grpo_deepmath_dapo;
# set it, e.g. STAGE=grpo_deepmath_dapo_lr1e-3, to keep a variant run apart: merge.sh and eval.sh
# accept any grpo_deepmath_dapo* stage)
# GRPO_DATA swaps the training set for another verl RL parquet with the same columns (default
# data/deepmath/grpo_deepmath_hard.parquet); give such a run its own STAGE.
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
STAGE=${STAGE:-grpo_deepmath_dapo}   # output stage name, e.g. grpo_deepmath_dapo_lr1e-3 for a variant
OUT=$CKPT_ROOT/$STAGE/$MODEL/$INIT
DATA=${GRPO_DATA:-$RUN_ROOT/data/deepmath/grpo_deepmath_hard.parquet}   # another verl RL parquet, e.g. data/rl_or_opd/grpo_math.parquet
[ -f "$DATA" ] || { echo "$DATA missing: run scripts/build_deepmath_hard_data.py first" >&2; exit 1; }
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
    actor_rollout_ref.actor.optim.lr=1e-4 \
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
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.metric=acc \
    algorithm.rollout_correction.bypass_mode=True \
    algorithm.rollout_correction.loss_type=reinforce \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=1e9 \
    reward.reward_manager.source=importlib \
    reward.reward_manager.name=DeepMathRewardManager \
    reward.reward_manager.module.path="$RUN_ROOT/scripts/deepmath_reward.py" \
    trainer.v1.sampler.custom_sampler.path="$RUN_ROOT/scripts/dapo_replay_buffer.py" \
    trainer.v1.sampler.custom_sampler.name=DapoReplayBuffer \
    ++trainer.v1.sampler.sampler_kwargs.filter_groups_metric=acc \
    ++trainer.v1.sampler.sampler_kwargs.train_batch_size=128 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=100 \
    trainer.save_freq=25 \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    trainer.default_local_dir="$OUT" \
    trainer.project_name=deepmath-grpo-dapo \
    trainer.experiment_name="$STAGE-$MODEL-$INIT" \
    "trainer.logger=${LOGGER:-[console,file]}" \
    trainer.n_gpus_per_node="$NGPU" \
    trainer.nnodes=1 \
    trainer.resume_mode=auto \
    "$@"
