#!/usr/bin/env bash
# Optional chain (prepared 2026-11-14, NOT started): when the Qwen3-4B pipeline (run_full.sh, PID $1)
# has exited, run a $8 GRPO smoke test of Llama-3.2-3B and, only if it completes with a summary, the
# full Llama pipeline (SFT x3 -> evals -> GRPO -> evals -> report). Any failure stops the chain.
#   nohup setsid scripts/after_4b_llama.sh <4B run_full PID> > logs/after_4b_llama.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
while kill -0 "$1" 2>/dev/null; do sleep 60; done
mkdir -p logs/llama-3.2-3b
if [ ! -f runs/qwen3-4b/rl/main/summary.json ] || ! grep -q "Pure RL by checkpoint" reports/qwen3-4b/results.md 2>/dev/null; then
    echo "$(date) 4B pipeline did not finish cleanly; not starting Llama"; exit 1
fi
echo "$(date) 4B done; Llama smoke"
export EXP=llama-3.2-3b
source scripts/env.sh
[ -f models/Llama-3.2-3B-chat/config.json ] || $PY -m src.prepare_llama > logs/llama-3.2-3b/prepare_llama.log 2>&1 || { echo "prepare failed"; exit 1; }
[ -f data/splits/llama3/pool_sft_tok.parquet ] || $PY -m src.data tokenize > logs/llama-3.2-3b/tokenize.log 2>&1
GPUS=0,1,2,3,4,5,6,7 scripts/rl.sh --out runs/llama-3.2-3b/smoke/rl --budget 8 --checkpoint-every 100 > logs/llama-3.2-3b/smoke_rl.log 2>&1
if [ ! -f runs/llama-3.2-3b/smoke/rl/summary.json ]; then echo "$(date) Llama smoke failed; see logs/llama-3.2-3b/smoke_rl.log"; exit 1; fi
grep "\[budget\]" logs/llama-3.2-3b/smoke_rl.log
mkdir -p reports/llama-3.2-3b && cp runs/llama-3.2-3b/smoke/rl/summary.json reports/llama-3.2-3b/smoke_rl_summary.json
rm -rf runs/llama-3.2-3b/smoke checkpoints/llama-3.2-3b/smoke
sleep 60
echo "$(date) smoke ok; full Llama pipeline"
exec scripts/run_full.sh
