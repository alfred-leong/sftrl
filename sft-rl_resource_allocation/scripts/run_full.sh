#!/usr/bin/env bash
# Full $500 experiment on 8 GPUs, in order; stops at the first failure. Re-runnable: finished
# stages are skipped (SFT runs with summary.json, RL resumes from its latest checkpoint, evals
# with existing results).
#   nohup scripts/run_full.sh > logs/qwen3-1.7b/run_full.log 2>&1 &            # Qwen3-1.7B-Base
#   EXP=qwen3-4b nohup scripts/run_full.sh > logs/qwen3-4b/run_full.log 2>&1 &   # configs/exp/qwen3-4b overlay
#   EXP=llama-3.2-3b nohup scripts/run_full.sh > logs/llama-3.2-3b/run_full.log 2>&1 &
# Outputs go to runs/$EXP, eval_results/$EXP, reports/$EXP, logs/$EXP, checkpoints/$EXP (EXP unset: qwen3-1.7b).
set -euo pipefail
source "$(dirname "$0")/env.sh"
export GPUS=0,1,2,3,4,5,6,7
export EXP=${EXP:-}
X=/${EXP:-qwen3-1.7b}
RUNS=runs$X; REP=reports$X; LOGS=logs$X; EVALS=eval_results$X
mkdir -p "$LOGS" "$REP"
cfg() { $PY -c "from src.data import data_cfg; print(data_cfg().get('$1', '${2:-}'))"; }

# Every stage needs all 8 GPUs empty. A leftover process (e.g. an orphaned vLLM engine) would make a
# stage fail at startup, so wait up to 10 min for the GPUs to drain, then stop with the culprits listed.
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

# 0. prepared base model (CPU only): Qwen3 -> distinct <think>/</think> init; Llama -> chat template + stop tokens
PREP=$(cfg prepare_module src.init_special_tokens)
if [ ! -f "$(cfg model_path)/config.json" ]; then
    $PY -m "$PREP" > "$LOGS/${PREP#src.}.log" 2>&1
fi
# student-tokenizer SFT cache (only for non-Qwen3 tokenizers; Qwen3 uses the shared data/splits cache)
TOKDIR=$(cfg sft_tok_dir)
if [ -n "$TOKDIR" ] && [ ! -f "$TOKDIR/pool_sft_tok.parquet" ]; then
    $PY -m src.data tokenize > "$LOGS/tokenize.log" 2>&1
fi

gpus_free calibration
# 1. SFT throughput calibration (200 steps on 8 GPUs; its cost is not charged to any arm)
if [ ! -f "$RUNS/sft_calibration/.done" ]; then
    scripts/sft.sh --calibrate --out "$RUNS/sft_calibration" > "$LOGS/sft_calibration.log" 2>&1
    touch "$RUNS/sft_calibration/.done"
fi
cat "$($PY -c "from src.data import load_yaml; print(load_yaml('sft.yaml')['throughput_file'])")"

gpus_free sft
# 2. plan n for each active scenario; run SFT smallest n first
$PY -m src.sft_plan | tee "$LOGS/sft_plan.txt"
for sc in $($PY -c "
import json; p = json.load(open('$REP/sft_plan.json'))
print(' '.join(sorted(p, key=lambda s: p[s]['n'])))"); do
    if [ ! -f "$RUNS/sft/$sc/summary.json" ]; then
        rm -rf "$RUNS/sft/$sc"
        gpus_free "sft $sc"
        scripts/sft.sh --scenario "$sc" --out "$RUNS/sft/$sc" > "$LOGS/sft_$sc.log" 2>&1
    fi
done

gpus_free eval_sft
# 3. evaluate the original base (reference only), then SFT checkpoints (+ patched base), before the long RL run
if [ "$(cfg original_model_path)" != "$(cfg model_path)" ] && [ ! -f "$EVALS/base_original/summary.json" ]; then
    $PY -m src.evaluate --model "$(cfg original_model_path)" --tag base_original \
        --ledger-log "$RUNS/eval_gpu.jsonl" > "$LOGS/eval_base_original.log" 2>&1
fi
$PY -m src.eval_runs --runs "$(ls -d $RUNS/sft/* | paste -sd,)" > "$LOGS/eval_sft.log" 2>&1

gpus_free rl
# 4. pure RL (resumes automatically if a checkpoint exists)
if [ ! -f "$RUNS/rl/main/summary.json" ]; then
    scripts/rl.sh --out "$RUNS/rl/main" > "$LOGS/rl_main.log" 2>&1
fi

gpus_free eval_all
# 5. evaluate RL checkpoints, then the report
$PY -m src.eval_runs > "$LOGS/eval_all.log" 2>&1
$PLOT_PY src/plot.py | tee "$LOGS/report.txt"
