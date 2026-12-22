#!/usr/bin/env bash
# one-off (2026-11-15): plain-template Llama — tokenize, plan, first SFT run only; health check before the rest
set -euo pipefail
export EXP=llama-3.2-3b
source scripts/env.sh
export GPUS=0,1,2,3,4,5,6,7
$PY -m src.data tokenize > logs/llama-3.2-3b/tokenize.log 2>&1
$PY -m src.sft_plan | tee logs/llama-3.2-3b/sft_plan.txt
scripts/sft.sh --scenario frontier_flagship@1.0 --out runs/llama-3.2-3b/sft/frontier_flagship@1.0 > "logs/llama-3.2-3b/sft_frontier_flagship@1.0.log" 2>&1
cat runs/llama-3.2-3b/sft/frontier_flagship@1.0/summary.json | head -30
