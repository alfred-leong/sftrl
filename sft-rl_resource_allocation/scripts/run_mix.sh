#!/usr/bin/env bash
# Mixed SFT->GRPO allocation (configs/exp/$EXP/mix.yaml), all variants in order, 8 GPUs. Stops at the
# first failure; re-runnable (finished SFT runs are kept, GRPO resumes from its latest checkpoint,
# existing evals are skipped).
#   EXP=qwen3-1.7b-sft2rl nohup setsid scripts/run_mix.sh > logs/qwen3-1.7b-sft2rl/run_mix.log 2>&1 < /dev/null &
set -euo pipefail
source "$(dirname "$0")/env.sh"
export GPUS=0,1,2,3,4,5,6,7
export EXP=${EXP:-qwen3-1.7b-sft2rl}
RUNS=runs/$EXP; REP=reports/$EXP; LOGS=logs/$EXP; EVALS=eval_results/$EXP
mkdir -p "$LOGS" "$REP" "$EVALS"
MIX=configs/exp/$EXP/mix.yaml

gpus_free() {
    for i in $(seq 1 60); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)
        [ "$used" -eq 0 ] && return 0
        sleep 10
    done
    echo "GPUs still busy before stage '$1':" >&2
    nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv >&2
    exit 1
}
# the start model is the same as in the pure study (mix.yaml base_exp): reuse its base evaluation
BASE_EXP=$($PY -c "import yaml; print(yaml.safe_load(open('$MIX')).get('base_exp', 'qwen3-1.7b'))")
[ -e "$EVALS/base" ] || ln -s "../$BASE_EXP/base" "$EVALS/base"
SC=$($PY -c "import yaml; print(yaml.safe_load(open('$MIX'))['scenario'])")
BUDGET=$($PY -c "from src.data import load_yaml; print(load_yaml('cost.yaml')['cost']['budget_usd'])")
summ() { $PY -c "import json; print(json.load(open('$1/summary.json'))['$2'])"; }

for V in $($PY -c "import yaml; print(' '.join(yaml.safe_load(open('$MIX'))['variants']))"); do
    F=$($PY -c "import yaml; print(yaml.safe_load(open('$MIX'))['variants']['$V'])")
    B=$($PY -c "print($F * $BUDGET)")
    echo "$(date) === $V: SFT budget \$$B of \$$BUDGET"
    # 1. SFT on the first n traces (n from the sft_plan rule at budget B); no $-milestone checkpoints
    if [ ! -f "$RUNS/sft/$V/summary.json" ]; then
        rm -rf "$RUNS/sft/$V"
        gpus_free "sft $V"
        scripts/sft.sh --scenario "$SC" --budget "$B" --milestones 1e12 --out "$RUNS/sft/$V" > "$LOGS/sft_$V.log" 2>&1
    fi
    N=$(summ "$RUNS/sft/$V" n_traces); SPENT=$(summ "$RUNS/sft/$V" cum_total_usd); BEST=$(summ "$RUNS/sft/$V" best_path)
    echo "$(date) $V SFT done: n=$N spent \$$SPENT stop $(summ "$RUNS/sft/$V" stop_reason) best $BEST"
    gpus_free "eval sft $V"
    $PY -m src.eval_runs --runs "$RUNS/sft/$V" > "$LOGS/eval_sft_$V.log" 2>&1
    # 2. GRPO from the SFT min-val-loss checkpoint on pool[n:], ledger starting at the SFT spend
    if [ ! -f "$RUNS/rl/$V/summary.json" ]; then
        gpus_free "rl $V"
        scripts/rl.sh --out "$RUNS/rl/$V" --model "$BEST" --pool-from "$N" --prior-usd "$SPENT" > "$LOGS/rl_$V.log" 2>&1
    fi
    echo "$(date) $V GRPO done: $(grep -o '"stop_reason": "[a-z_]*"' "$RUNS/rl/$V/summary.json")"
    gpus_free "eval rl $V"
    $PY -m src.eval_runs --runs "$RUNS/rl/$V" > "$LOGS/eval_rl_$V.log" 2>&1
    $PLOT_PY src/plot_mix.py > "$LOGS/report.txt" 2>&1 || echo "report failed (see $LOGS/report.txt); continuing"
done
echo "$(date) all variants done"
