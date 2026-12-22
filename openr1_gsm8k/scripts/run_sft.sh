#!/usr/bin/env bash
# Launch SFT on 8 GPUs via accelerate DDP.
#   scripts/run_sft.sh configs/sft/seed1.yaml [--resume_from_checkpoint DIR]
set -euo pipefail

ENV_NAME="${ENV_NAME:-sft2rl}"
CONFIG="${1:?usage: run_sft.sh CONFIG [extra args]}"
shift || true
REPO="$(cd "$(dirname "$0")/.." && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
# Allocated GPUs 4-7 only. Override by exporting CUDA_VISIBLE_DEVICES before calling.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
# Qwen3.5 linear-attn uses flash-linear-attention (TileLang/Triton), which JIT-compiles
# CUDA kernels via nvcc. The env's pip CUDA toolkit is version-skewed (cicc PTX 9.2 vs
# ptxas 13.0), so point the compilers at a CONSISTENT system toolkit (12.9). The driver
# (CUDA 13.2) runs the resulting sm_90 cubins fine; torch keeps using its bundled cu13.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="${CUDA_HOME}/bin:${PATH}"
# Reduce allocator fragmentation (helps with the large transient 248k-vocab logit tensors).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Accelerate config (GPU count). Default 4-GPU DDP; override with ACCEL_CONFIG=ddp3.yaml
# for a 3-GPU run. Must match the number of GPUs in CUDA_VISIBLE_DEVICES.
ACCEL_CONFIG="${ACCEL_CONFIG:-${REPO}/configs/accelerate/ddp.yaml}"

accelerate launch --config_file "${ACCEL_CONFIG}" \
  -m sft2rl.train --config "${CONFIG}" "$@"
