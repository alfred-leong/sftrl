#!/usr/bin/env bash
# Pure-SFT arm (or throughput calibration).
#   GPUS=0,1,2,3,4,5,6,7 scripts/sft.sh --scenario open_r1_class@1.0 --out runs/qwen3-1.7b/sft/open_r1_class@1.0
#   GPUS=0,1,2,3,4,5,6,7 scripts/sft.sh --calibrate --out runs/qwen3-1.7b/sft_calibration
#   smoke: GPUS=4,5,6,7 scripts/sft.sh --scenario open_r1_class@1.0 --budget 5 --out runs/qwen3-1.7b/smoke/sft
set -euo pipefail
source "$(dirname "$0")/env.sh"
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export CUDA_VISIBLE_DEVICES=$GPUS
"$(dirname "$PY")/torchrun" --standalone --nproc_per_node="$NGPU" -m src.sft_train "$@"
