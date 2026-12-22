#!/usr/bin/env bash
# LoRA GRPO on the math rows of data/rl_or_opd (data/rl_or_opd/grpo_math.parquet) with verl.
#
#   GPUS=0,1,2,3,4,5,6,7 scripts/grpo.sh <model> <sft_step|base> [extra hydra overrides...]
#
#   <sft_step>  start from the SFT checkpoint at that step, merged into an HF model by
#               scripts/merge_lora.py (checkpoints/sft/<model>/hf/global_step_<sft_step>)
#   base        start from the model itself (no SFT)
#
# Hyperparameters follow tinker-cookbook's RL loop as used by the distillation recipe
# (recipes/distillation/on_policy_distillation.py + rl/train.py, commit 1c03a20), with the
# math reward of recipes/math_rl (scripts/cookbook_math_reward.py):
#   LoRA rank 128, alpha 32 (scale alpha/r = 0.25, Tinker's convention: alpha fixed at 32, so the
#   learning rate carries across ranks), on attention + MLP (a fresh adapter on top of the merged
#   SFT model). Rank 128 and lr 1e-4 match the cookbook's on-policy distillation recipe, so GRPO
#   and a later OPD run share the adapter and optimizer settings
#   4 rollouts per prompt, 128 prompts = 512 rollouts per step, temperature 1.0, top_p 1.0
#   prompts over 1024 tokens are dropped (the cookbook truncates them)
#   advantage = reward - group mean (no std normalization), no KL penalty, no entropy bonus
#   loss = Tinker's importance_sampling: -(pi_theta / pi_sampler) * A per token, untruncated,
#          one optimizer step per batch (verl: bypass_mode with old logprobs = vLLM's, and
#          the bypass REINFORCE loss set on the actor; verl's v1 trainer does not set it itself)
#   Adam lr 1e-4 constant, beta1 0.9, beta2 0.95, eps 1e-8, no weight decay, no clipping
# plus this study's changes: 1 epoch, a checkpoint every 25 steps (and the last, 274), and
# rollouts up to 32768 tokens including the prompt (vLLM max_model_len 32768, as in
# scripts/eval.sh; the cookbook samples 16384 new tokens). A 16384 cap taught the model to stop early and lowered AIME at 32K eval.
#
# Output: checkpoints/grpo/<model>/<sft_step|base>/global_step_<N>/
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
OUT=$CKPT_ROOT/grpo/$MODEL/$INIT
DATA=$RUN_ROOT/data/rl_or_opd/grpo_math.parquet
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
    actor_rollout_ref.actor.optim.weight_decay=0.0 \
    actor_rollout_ref.actor.optim.clip_grad=1e9 \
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
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.temperature=1.0 \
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
    algorithm.norm_adv_by_std_in_grpo=False \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.bypass_mode=True \
    algorithm.rollout_correction.loss_type=reinforce \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=1e9 \
    reward.reward_manager.source=importlib \
    reward.reward_manager.name=CookbookMathRewardManager \
    reward.reward_manager.module.path="$RUN_ROOT/scripts/cookbook_math_reward.py" \
    trainer.total_epochs=1 \
    trainer.save_freq=25 \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    trainer.default_local_dir="$OUT" \
    trainer.project_name=openthoughts-grpo \
    trainer.experiment_name="$MODEL-$INIT" \
    "trainer.logger=${LOGGER:-[console,file]}" \
    trainer.n_gpus_per_node="$NGPU" \
    trainer.nnodes=1 \
    trainer.resume_mode=auto \
    "$@"
