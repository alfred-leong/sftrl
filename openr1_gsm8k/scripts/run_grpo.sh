#!/usr/bin/env bash
# Launch GRPO (RL) on GPUs 4-7 via accelerate DDP (vLLM colocate).
#   scripts/run_grpo.sh configs/rl/seed1.yaml [--resume_from_checkpoint DIR]
set -euo pipefail

ENV_NAME="${ENV_NAME:-sft2rl-rl}"
CONFIG="${1:?usage: run_grpo.sh CONFIG [extra args]}"
shift || true
REPO="$(cd "$(dirname "$0")/.." && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
# Allocated GPUs 4-7 only. Override by exporting CUDA_VISIBLE_DEVICES before calling.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
# Qwen3.5 linear-attn (gated-delta-net) JIT-compiles kernels via nvcc -> consistent toolkit.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# vLLM colocate: each DDP rank runs its own engine on its GPU (external_launcher).
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
# Accelerate config (GPU count). Default 4-GPU DDP; override with ACCEL_CONFIG=ddp3.yaml
# for a 3-GPU run. Must match the GPU count in CUDA_VISIBLE_DEVICES.
ACCEL_CONFIG="${ACCEL_CONFIG:-${REPO}/configs/accelerate/ddp.yaml}"
# Rendezvous port. Two concurrent lanes on the same host must NOT share it, so any
# script that launches more than one GRPO at once should set MAIN_PORT per lane.
MAIN_PORT="${MAIN_PORT:-29500}"

accelerate launch --config_file "${ACCEL_CONFIG}" --main_process_port "${MAIN_PORT}" \
  -m sft2rl.rl.train_grpo --config "${CONFIG}" "$@"
