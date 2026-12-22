#!/usr/bin/env bash
# LoRA on-policy distillation (OPD) from a teacher model on the GRPO math prompts
# (data/rl_or_opd/grpo_math.parquet), with verl's on-policy distillation trainer.
#
#   GPUS=0,1,2 scripts/opd.sh <model> <sft_step|base> [extra hydra overrides...]
#
#   <sft_step>  start from the SFT checkpoint at that step (checkpoints/sft/<model>/hf/global_step_<N>)
#   base        start from the model itself (no SFT)
#   TEACHER     teacher model under models/ (default Qwen3-8B); must share the student's tokenizer
#   TEACHER_GPUS  how many of GPUS hold the teacher (default 1); the rest train and sample the student
#
# The algorithm is tinker-cookbook's on-policy distillation (distillation/train_on_policy.py and
# recipes/distillation/on_policy_distillation.py, commit 1c03a20), the method of the Thinking
# Machines "On-Policy Distillation" post. The cookbook runs on the hosted Tinker service, so it is
# reproduced here in verl rather than run as is:
#   per-token advantage = -(log pi_student(y_t) - log pi_teacher(y_t)), the negative k1 estimate of
#   the reverse KL on the student's own samples; no task reward in the loss, no discounting
#   (kl_penalty_coef 1, kl_discount_factor 0)
#   loss = Tinker's importance_sampling: -(pi_theta / pi_sampler) * A per token, one optimizer step
#   per batch. verl: PG OPD (loss_mode k1, use_policy_gradient) with the vanilla policy loss, clip
#   range 1e9 (no clipping) and bypass_mode (old logprobs = vLLM's sampling logprobs). verl's vanilla
#   loss keeps dual-clip PPO's cap of 3 on the ratio for negative advantages, and its k1 uses the
#   trainer's logprobs for pi_student where the cookbook uses the sampler's; with one optimizer step
#   per batch both ratios stay ~1 (see actor IS metrics)
#   teacher: Qwen3-8B, which the post used for its reasoning experiment (its footnote: "We actually
#   use Qwen3-8B as a teacher, as it performs slightly better" than Qwen3-32B). It scores the
#   student's prompt + response tokens as they are (same Qwen3 chat template and tokenizer)
#   LoRA rank 128, alpha 32, Adam lr 1e-4 constant (beta 0.9/0.95, eps 1e-8, no weight decay, no
#   clipping), 4 samples per prompt, temperature 1.0: the cookbook's OPD settings
# and, as in scripts/grpo.sh, so GRPO and OPD differ only in the training signal: 128 prompts per
# step (cookbook: 512), the GRPO math prompts (cookbook: DeepMath), 1 epoch (274 steps).
# Also: a checkpoint every 25 steps (and the last), and rollouts up to 16384 new tokens as in the
# cookbook's OPD command (scripts/grpo.sh uses 32768 including the prompt; OPD has no penalty for
# a cut-off rollout, and 16384 halves generation time). The cookbook math reward is still computed
# on every rollout and logged (critic/score/*), but it is not in the loss.
#
# Output: checkpoints/opd/<model>/<sft_step|base>/global_step_<N>/ (LoRA adapter + optimizer state);
# export with scripts/merge.sh like a GRPO checkpoint. Re-running the same command resumes.
# MAX_TOKENS_PER_GPU (default 33792) sets the micro-batch token budget; it must be >= 17408
# (prompt + response, 1024 + 16384).
set -euo pipefail
source "$(dirname "$0")/models.sh"

MODEL=${1:?usage: GPUS=.. $0 <model> <sft_step|base> [hydra overrides...]}
INIT=${2:?usage: GPUS=.. $0 <model> <sft_step|base> [hydra overrides...]}
shift 2
resolve_model "$MODEL"
if [ "$INIT" = base ]; then
    INIT_PATH=$CKPT_ROOT/model_views/$MODEL
    make_model_view "$INIT_PATH"
else
    INIT_PATH=$CKPT_ROOT/sft/$MODEL/hf/global_step_$INIT
    [ -d "$INIT_PATH" ] || { echo "$INIT_PATH missing: run scripts/merge.sh sft $MODEL $INIT first" >&2; exit 1; }
fi
TEACHER=${TEACHER:-Qwen3-8B}
TEACHER_PATH=$FINETUNED/$TEACHER
[ -d "$TEACHER_PATH" ] || { echo "$TEACHER_PATH missing: run scripts/download.py models" >&2; exit 1; }
GPUS=${GPUS:?set GPUS, e.g. GPUS=0,1,2}
NGPU=$(gpu_count "$GPUS")
TEACHER_GPUS=${TEACHER_GPUS:-1}
STUDENT_GPUS=$((NGPU - TEACHER_GPUS))
[ "$STUDENT_GPUS" -ge 1 ] || { echo "need more GPUs than TEACHER_GPUS=$TEACHER_GPUS" >&2; exit 1; }
OUT=$CKPT_ROOT/opd/$MODEL/$INIT
DATA=$RUN_ROOT/data/rl_or_opd/grpo_math.parquet
PROMPT_LEN=1024
RESPONSE_LEN=16384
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
    data.max_prompt_length=$PROMPT_LEN \
    data.max_response_length=$RESPONSE_LEN \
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
    actor_rollout_ref.rollout.max_model_len=$((PROMPT_LEN + RESPONSE_LEN)) \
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
    distillation.enabled=True \
    distillation.n_gpus_per_node="$TEACHER_GPUS" \
    distillation.nnodes=1 \
    distillation.teacher_models.teacher_model.model_path="$TEACHER_PATH" \
    distillation.teacher_models.teacher_model.inference.name=vllm \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1 \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization="${TEACHER_GPU_MEM:-0.8}" \
    distillation.teacher_models.teacher_model.inference.max_model_len=$((PROMPT_LEN + RESPONSE_LEN + 1)) \
    distillation.distillation_loss.loss_mode=k1 \
    distillation.distillation_loss.use_policy_gradient=True \
    distillation.distillation_loss.policy_loss_mode=vanilla \
    distillation.distillation_loss.use_task_rewards=False \
    distillation.distillation_loss.clip_ratio=1e9 \
    distillation.distillation_loss.clip_ratio_low=1e9 \
    distillation.distillation_loss.clip_ratio_high=1e9 \
    distillation.distillation_loss.loss_max_clamp=null \
    distillation.distillation_loss.log_prob_min_clamp=null \
    reward.reward_manager.source=importlib \
    reward.reward_manager.name=CookbookMathRewardManager \
    reward.reward_manager.module.path="$RUN_ROOT/scripts/cookbook_math_reward.py" \
    trainer.total_epochs=1 \
    trainer.save_freq=25 \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    trainer.default_local_dir="$OUT" \
    trainer.project_name=openthoughts-opd \
    trainer.experiment_name="$MODEL-$INIT-$TEACHER" \
    "trainer.logger=${LOGGER:-[console,file]}" \
    trainer.n_gpus_per_node="$STUDENT_GPUS" \
    trainer.nnodes=1 \
    trainer.resume_mode=auto \
    "$@"
