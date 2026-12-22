#!/usr/bin/env bash
# Pure-RL arm (GRPO from base, verl).
#   GPUS=0,1,2,3,4,5,6,7 scripts/rl.sh --out runs/qwen3-1.7b/rl/main
#   smoke: GPUS=4,5,6,7 scripts/rl.sh --out runs/qwen3-1.7b/smoke/rl --budget 5 --gpus 4 --checkpoint-every 1 \
#          data.train_batch_size=16 actor_rollout_ref.actor.ppo_mini_batch_size=8
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}
$PY -m src.rl_train "$@"
