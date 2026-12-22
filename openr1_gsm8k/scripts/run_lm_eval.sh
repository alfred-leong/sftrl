#!/usr/bin/env bash
# Benchmark a merged model dir with lm-evaluation-harness (vLLM backend) on GPUs 4-7.
#   scripts/run_lm_eval.sh MODEL_DIR OUT_DIR [TASKS] [EXTRA lm_eval args...]
# Example:
#   scripts/run_lm_eval.sh /external2/.../merged/qwen3-seed1-sft \
#       /external2/.../eval/downstream/p100-SFT \
#       "gsm8k,humaneval_instruct,ifeval,truthfulqa_mc2"
#
# THINKING OFF (critical): every SFT/RL run uses enable_thinking=false. Qwen3's chat
# template injects the empty <think>\n\n</think> block ONLY when thinking is off; leaving
# it undefined turns thinking ON, so the base / less-SFT'd models reason until the token
# cap and never emit an answer (clipped ~0.90, code reward ~0.008). We enforce it via the
# vLLM backend's native `enable_thinking=False` model arg + `--apply_chat_template`, so
# these numbers are comparable to the RL eval_reward series.
# HumanEval executes model-generated code locally -> needs --confirm_run_unsafe_code.
set -euo pipefail

ENV_NAME="${ENV_NAME:-sft2rl-eval}"
MODEL_DIR="${1:?usage: run_lm_eval.sh MODEL_DIR OUT_DIR [TASKS] [extra...]}"
OUT_DIR="${2:?need OUT_DIR}"
# All lm-eval built-ins: gsm8k (math), humaneval (code, pass@1), ifeval (instruction
# following), truthfulqa_mc2 (truthfulness). BigCodeBench / LiveCodeBench are NOT in
# lm-eval 0.4.12 -> would need their native packages separately.
TASKS="${3:-gsm8k,humaneval_instruct,ifeval,truthfulqa_mc2}"
shift 3 || shift $# || true
REPO="$(cd "$(dirname "$0")/.." && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export HF_ALLOW_CODE_EVAL=1          # some code-eval task paths still gate on this
# The stored ~/.cache/huggingface token is broken (401s even on PUBLIC datasets), which
# blocks downloading the benchmark datasets. Force anonymous hub access (these datasets
# need no auth) by pointing HF_TOKEN_PATH at an empty file. Non-destructive: we do NOT
# touch the user's real token file.
export HF_TOKEN_PATH="${REPO}/configs/lm_eval/.hf_anon_token"
: > "${HF_TOKEN_PATH}"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN 2>/dev/null || true
# Custom task YAMLs (if any) live here.
export LM_EVAL_INCLUDE="${REPO}/configs/lm_eval/tasks"

mkdir -p "${OUT_DIR}"
# max_gen_toks default 256 truncates GSM8K CoT / IFEval -> bump to 1024.
# max_model_len 4096 fits all four tasks and is faster than 8192.
# lm-eval REQUIRES think_end_token when enable_thinking=True (it splits the reasoning off
# and scores only the post-</think> answer). Qwen3's end-of-think token is </think>.
THINK_END_ARG=""
[ "${ENABLE_THINKING:-False}" = "True" ] && THINK_END_ARG=",think_end_token=${THINK_END_TOKEN:-</think>}"
MODEL_ARGS="pretrained=${MODEL_DIR},dtype=bfloat16,gpu_memory_utilization=${GPU_MEM_UTIL:-0.85},max_model_len=${MAX_MODEL_LEN:-4096},tensor_parallel_size=${TP:-1},enforce_eager=False,enable_thinking=${ENABLE_THINKING:-False},max_gen_toks=${MAX_GEN_TOKS:-1024}${THINK_END_ARG}"

# Optional system turn. Study E's SFT data carries its own R1-style system prompt
# (paper_prompts.OPENR1_SYSTEM) and its GRPO rollout uses the same string, so the eval
# prompt must carry it too or the policy is scored out of format. Passed here rather
# than baked into doc_to_text so one task YAML can serve any prompt convention.
SYS_ARG=()
[ -n "${SYSTEM_INSTRUCTION:-}" ] && SYS_ARG=(--system_instruction "${SYSTEM_INSTRUCTION}")

lm_eval --model vllm \
  --model_args "${MODEL_ARGS}" \
  --tasks "${TASKS}" \
  --batch_size "${BATCH_SIZE:-auto}" \
  --include_path "${LM_EVAL_INCLUDE}" \
  --output_path "${OUT_DIR}" \
  --apply_chat_template \
  "${SYS_ARG[@]}" \
  --confirm_run_unsafe_code \
  --log_samples \
  "$@"
