#!/usr/bin/env bash
# Counterfactual SFT->GRPO switch points (user request 2026-11-19): Llama 75/25, GRPO from SFT checkpoints other
# than the min-val-loss one (epoch 2, the original run rl/sft75_rl25):
#   epoch_1.5 (highest RL-readiness)  -> rl/sft75_rl25_from_ep1.5
#   epoch_2.5 (last, = SFT final)     -> rl/sft75_rl25_from_ep2.5
# Same SFT data (pool[:n]), same GRPO pool (pool[n:]), settings and seed. The ledger starts at the spend at which
# that checkpoint existed (ep 1.5: $352.03; ep 2.5: $367.49 = the original's prior, since the original also trained
# to epoch 2.5 to detect the val-loss upturn), so checkpoints land at the same cumulative-$ milestones
# ($400, $450, $500). Then the standard evals (eval_runs) and val at temp 1.0, top_p 1.0 (eval_results/<EXP>/temp1.0).
# Waits for scripts/run_temp1_bench.sh and run_transition_analysis.sh to exit. Re-runnable.
#   nohup setsid scripts/run_switch_grpo.sh > logs/llama-3.2-3b-sft2rl/run_switch_grpo.log 2>&1 < /dev/null &
set -euo pipefail
source "$(dirname "$0")/env.sh"
export GPUS=0,1,2,3,4,5,6,7 EXP=llama-3.2-3b-sft2rl
SFT=runs/$EXP/sft/sft75_rl25; LOGS=logs/$EXP
gpus_free() {
    for i in $(seq 1 60); do
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)" -eq 0 ] && return 0
        sleep 10
    done
    echo "GPUs still busy before $1" >&2; nvidia-smi --query-compute-apps=pid,used_memory --format=csv >&2; exit 1
}
while pgrep -f "bash scripts/run_temp1_bench|bash scripts/run_transition_analysis" >/dev/null; do sleep 120; done
for LAB in 1.5 2.5; do
    OUT=runs/$EXP/rl/sft75_rl25_from_ep$LAB; NAME=$(basename $OUT)
    read N CKPT SPENT < <($PY -c "
import json; s=json.load(open('$SFT/summary.json')); p=[p for p in json.load(open('$SFT/eval_index.json')) if p['label']=='epoch_$LAB'][0]
print(s['n_traces'], p['path'], p['cum_usd'])")
    echo "$(date) === $NAME: GRPO from $CKPT, pool-from $N, prior \$$SPENT"
    if [ ! -f "$OUT/summary.json" ]; then
        gpus_free "rl $NAME"
        scripts/rl.sh --out "$OUT" --model "$CKPT" --pool-from "$N" --prior-usd "$SPENT" > "$LOGS/rl_$NAME.log" 2>&1
    fi
    echo "$(date) $NAME GRPO done: $(grep -o '"stop_reason": "[a-z_]*"' "$OUT/summary.json")"
    gpus_free "eval $NAME"
    $PY -m src.eval_runs --runs "$OUT" > "$LOGS/eval_rl_$NAME.log" 2>&1
    for spec in $($PY -c "
import json; print(' '.join(f\"{p['tag']}={p['path']}\" for p in json.load(open('$OUT/eval_index.json'))))"); do
        tag=${spec%%=*}; path=${spec#*=}
        [ -f eval_results/$EXP/temp1.0/$tag/summary.json ] && continue
        gpus_free "temp1 $tag"
        $PY -m src.evaluate --model "$path" --tag "$tag" --sets val --temperature 1.0 --top-p 1.0 \
            --out-root eval_results/$EXP/temp1.0 --ledger-log runs/$EXP/eval_gpu.jsonl > $LOGS/temp1_$tag.log 2>&1
        echo "$(date) temp1.0 $tag: $(grep -o 'mean@8=[0-9.]*.*truncated_frac=[0-9.]*' $LOGS/temp1_$tag.log)"
    done
    echo "$(date) $NAME evals done"
done
echo "$(date) all done"
