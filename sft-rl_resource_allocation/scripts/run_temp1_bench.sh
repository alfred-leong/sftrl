#!/usr/bin/env bash
# Benchmarks (math500, aime24, aime25, amc23) at the GRPO rollout sampling (temp 1.0, top_p 1.0) on each
# allocation's final checkpoint, for reports/<EXP>/all_metrics_final_vs_sft_fraction_temp1.0.png.
# Waits for scripts/run_transition_analysis.sh to exit (it owns the GPUs). Re-runnable (finished tags skipped).
#   EXPS="llama-3.2-3b-sft2rl" nohup setsid scripts/run_temp1_bench.sh > logs/temp1_bench.log 2>&1 < /dev/null &
set -euo pipefail
source "$(dirname "$0")/env.sh"
export GPUS=0,1,2,3,4,5,6,7
while pgrep -f "bash scripts/run_transition_analysis" >/dev/null; do sleep 120; done
for i in $(seq 1 60); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)" -eq 0 ] && break
    [ $i -eq 60 ] && { echo "GPUs still busy" >&2; exit 1; }; sleep 10
done
echo "$(date) start"
for E in ${EXPS:-llama-3.2-3b-sft2rl}; do
    FINALS=$(EXP=$E $PLOT_PY -c "
import sys; sys.path.insert(0, 'src'); import plot_mix as P
print(' '.join(v['final_tag'] for v in P.variants() if v['final_tag']))")
    for spec in $(EXP=$E $PY -m src.transition_ckpts temp1 | tr ',' ' '); do
        tag=${spec%%=*}; path=${spec#*=}
        [[ " $FINALS " == *" $tag "* ]] || continue
        [ -f eval_results/$E/temp1.0_bench/$tag/summary.json ] && continue
        EXP=$E $PY -m src.evaluate --model "$path" --tag "$tag" --sets math500,aime24,aime25,amc23 --temperature 1.0 \
            --top-p 1.0 --out-root eval_results/$E/temp1.0_bench --ledger-log runs/$E/eval_gpu.jsonl > logs/$E/temp1_bench_$tag.log 2>&1
        echo "$(date) $E $tag done"
    done
    EXP=$E $PLOT_PY src/plot_mix.py > logs/$E/report.txt 2>&1
done
echo "$(date) all done"
