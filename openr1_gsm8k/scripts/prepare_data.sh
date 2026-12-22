#!/usr/bin/env bash
# One-time data prep shared by all seeds: stratified 90/10 split + tokenization
# (completion-only labels, max_seq_len from config).
set -euo pipefail

ENV_NAME="${ENV_NAME:-sft2rl}"
CONFIG="${1:-configs/sft/base.yaml}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"

echo "== Stratified split =="
python -m sft2rl.data.split --config "${CONFIG}"

echo "== Tokenize (completion-only) =="
python -m sft2rl.data.tokenize --config "${CONFIG}"

echo "Data prep complete."
