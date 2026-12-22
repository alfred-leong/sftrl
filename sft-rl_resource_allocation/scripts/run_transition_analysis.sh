#!/usr/bin/env bash
# SFT->RL transition analysis (user request 2026-11-19), 8 GPUs, sequential; re-runnable (finished pieces skipped).
#   1. val at the GRPO rollout sampling (temp 1.0, top_p 1.0) on key checkpoints -> eval_results/<EXP>/temp1.0/<tag>
#   2. rerun SFT runs that saved no half-epoch checkpoints (same seed/config + save_every_epochs 0.5):
#      Qwen sft25_rl75 -> sft25_rl75_rerun, Qwen and Llama pure SFT open_r1_class -> pure_sft_rerun; full evals
#   3. RL-readiness features (src/readiness.py) on the base and every mixed-run SFT checkpoint
#   nohup setsid scripts/run_transition_analysis.sh > logs/transition_analysis.log 2>&1 < /dev/null &
set -euo pipefail
source "$(dirname "$0")/env.sh"
export GPUS=0,1,2,3,4,5,6,7
Q=qwen3-1.7b-sft2rl; L=llama-3.2-3b-sft2rl

gpus_free() {
    for i in $(seq 1 60); do
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)" -eq 0 ] && return 0
        sleep 10
    done
    echo "GPUs still busy before '$1'" >&2; nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv >&2; exit 1
}

echo "$(date) === 1. temp-1.0 val evals"
for E in $L $Q; do
    for spec in $(EXP=$E $PY -m src.transition_ckpts temp1 | tr ',' ' '); do
        tag=${spec%%=*}; path=${spec#*=}
        [ -f eval_results/$E/temp1.0/$tag/summary.json ] && continue
        gpus_free "temp1 $tag"
        EXP=$E $PY -m src.evaluate --model "$path" --tag "$tag" --sets val --temperature 1.0 --top-p 1.0 \
            --out-root eval_results/$E/temp1.0 --ledger-log runs/$E/eval_gpu.jsonl > logs/$E/temp1_$tag.log 2>&1
        echo "$(date) $E $tag: $(grep -o 'mean@8=[0-9.]*.*truncated_frac=[0-9.]*' logs/$E/temp1_$tag.log)"
    done
done

echo "$(date) === 2. SFT reruns with half-epoch checkpoints"
sft_rerun() {   # EXP out args...
    local E=$1 OUT=$2; shift 2
    if [ ! -f "$OUT/summary.json" ]; then
        rm -rf "$OUT"; gpus_free "sft $OUT"
        EXP=$E scripts/sft.sh --scenario open_r1_class@1.0 --milestones 1e12 --out "$OUT" "$@" > logs/$E/sft_$(basename $OUT).log 2>&1
    fi
    echo "$(date) $OUT done: $(grep -o '"stop_reason": "[a-z_]*"' $OUT/summary.json)"
    gpus_free "eval $OUT"
    EXP=$E $PY -m src.eval_runs --runs "$OUT" > logs/$E/eval_sft_$(basename $OUT).log 2>&1
}
sft_rerun $Q runs/$Q/sft/sft25_rl75_rerun --budget 125
sft_rerun $Q runs/$Q/sft/pure_sft_rerun
sft_rerun $L runs/$L/sft/pure_sft_rerun

echo "$(date) === 3. readiness features"
for E in $L $Q; do
    gpus_free "readiness $E"
    EXP=$E $PY -m src.readiness --ckpts "$(EXP=$E $PY -m src.transition_ckpts readiness)" > logs/$E/readiness.log 2>&1
    grep "^\[" logs/$E/readiness.log | cut -c1-250
done
echo "$(date) all done"
