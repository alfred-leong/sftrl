#!/usr/bin/env bash
# Evaluate one model on validation + benchmarks (not charged to the budget).
#   scripts/eval.sh <model_dir> <tag> [extra args to src.evaluate, e.g. --gpus 0,1,2,3 --limit 5]
set -euo pipefail
source "$(dirname "$0")/env.sh"
$PY -m src.evaluate --model "$1" --tag "$2" "${@:3}"
