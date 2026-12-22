#!/usr/bin/env bash
# GRPO v2: LoRA GRPO with DAPO group filtering on DAPO-Math-17k with the v2 reward.
# scripts/grpo_deepmath_dapo.sh (v1) with the changes below; a separate script, stage and output directory.
#
#   GPUS=0,1,2,3 [MAX_RESPONSE=32768] scripts/grpo_dapo17k_v2.sh <model> <sft_step|base> [extra hydra overrides...]
#
# Changes from v1 (why: the v1 example analysis, Nov 2026 -- GRPO learnt to stop early and guess):
#   data     data/dapo17k/grpo_dapo17k.parquet (scripts/build_dapo17k_data.py): 13,947 AoPS competition problems,
#            all integer answers, decontaminated against AIME24/25, AMC23, MATH500 (was DeepMath difficulty >= 7,
#            38% yes/no answers, 28% of all answers "Yes")
#   reward   scripts/dapo_v2_reward.py: +1 correct, 0 wrong \boxed{} answer, -0.1 no answer (no </think> or no
#            \boxed{} after it; truncated responses land here), no overlong penalty (v1: +1 / -1 plus a soft
#            overlong penalty down to -1 more, so truncation scored -2)
#   length   MAX_RESPONSE (default 32768) response tokens: max_model_len = min(1024 + MAX_RESPONSE, 32768), the
#            model's context, so below a 31744 cap every prompt gets the full MAX_RESPONSE (v1: 32768 - prompt length)
#   sampling rollout temperature TEMPERATURE (default 1.0, as DAPO; v1 0.7). Evals still sample at 0.7.
# Unchanged: DAPO dynamic sampling on acc (groups all right or all wrong are dropped and refilled; so the -0.1 only
# matters inside groups with mixed correctness), 100 steps of 128 prompts x 8 rollouts, lr 1e-4
# constant, AdamW (0.9, 0.95), wd 0.01, grad clip 5, bypass-mode REINFORCE, token-mean, no KL, entropy 0,
# LoRA r128 / alpha 32, checkpoints every 25 steps. 13,947 rows at ~300-450 prompts drawn per step: verl starts a
# second pass over the data after ~35-45 steps.
#
# Output: checkpoints/$STAGE/<model>/<sft_step|base>/global_step_<N>/ (STAGE default grpo_dapo17k_v2; merge.sh and
# eval.sh accept any grpo_dapo17k* stage). CKPT_ROOT selects the SFT run, as in v1.
# MAX_TOKENS_PER_GPU (default 1024 + MAX_RESPONSE, the padded prompt + response width) sets the micro-batch token
# budget; it must be >= that.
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
STAGE=${STAGE:-grpo_dapo17k_v2}   # output stage name
MAX_RESPONSE=${MAX_RESPONSE:-32768}
MAX_MODEL_LEN=$((1024 + MAX_RESPONSE < 32768 ? 1024 + MAX_RESPONSE : 32768))   # Qwen3 max_position_embeddings 32768
OUT=$CKPT_ROOT/$STAGE/$MODEL/$INIT
DATA=${GRPO_DATA:-$RUN_ROOT/data/dapo17k/grpo_dapo17k.parquet}
[ -f "$DATA" ] || { echo "$DATA missing: run scripts/build_dapo17k_data.py first" >&2; exit 1; }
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
    data.max_response_length="$MAX_RESPONSE" \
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
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKENS_PER_GPU:-$((1024 + MAX_RESPONSE))}" \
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
    actor_rollout_ref.rollout.temperature="${TEMPERATURE:-1.0}" \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM:-0.6}" \
    actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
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
    reward.reward_manager.name=DapoV2RewardManager \
    reward.reward_manager.module.path="$RUN_ROOT/scripts/dapo_v2_reward.py" \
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
    trainer.project_name=grpo-dapo17k-v2 \
    trainer.experiment_name="$STAGE-$MODEL-$INIT" \
    "trainer.logger=${LOGGER:-[console,file]}" \
    trainer.n_gpus_per_node="$NGPU" \
    trainer.nnodes=1 \
    trainer.resume_mode=auto \
    "$@"
