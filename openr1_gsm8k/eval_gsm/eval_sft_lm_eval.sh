#!/usr/bin/env bash
# Original-backend reproduction: lm-eval harness + vLLM on frozen Math-GSM data.
# Usage: bash eval_sft_lm_eval.sh /path/to/merged-checkpoint
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:?usage: bash eval_sft_lm_eval.sh /path/to/merged-checkpoint}"
DATA_DIR="$SCRIPT_DIR/../../eval/data"
OUT_DIR="${OUT_DIR:-lm-eval-results}"
TASKS="grade_gsm8k,grade_svamp,grade_multiarith"

command -v lm_eval >/dev/null || { echo "lm_eval is not installed" >&2; exit 2; }
[ -f "$MODEL/config.json" ] || { echo "not a merged model directory: $MODEL" >&2; exit 2; }

export TP="${TP:-1}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
export MAX_GEN_TOKS="${MAX_GEN_TOKS:-1024}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
export BATCH_SIZE="${BATCH_SIZE:-auto}"
export ENABLE_THINKING=False TOKENIZERS_PARALLELISM=false

TASK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/math-gsm-lm-eval.XXXXXX")"
trap 'rm -rf "$TASK_DIR"' EXIT
for template in "$SCRIPT_DIR"/tasks/*.yaml; do
  sed "s|__DATA_DIR__|$DATA_DIR|g" "$template" > "$TASK_DIR/$(basename "$template")"
done
cp "$SCRIPT_DIR/tasks/gradeschool_utils.py" "$TASK_DIR/"

python - "$DATA_DIR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

data = Path(sys.argv[1])
fingerprint = json.loads((data / "fingerprint.json").read_text())
for filename in ("gsm8k_test300.jsonl", "svamp300.jsonl", "multiarith300.jsonl"):
    path = data / filename
    expected = fingerprint["sets"][path.stem]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"] or sum(1 for _ in path.open()) != expected["n"]:
        raise SystemExit(f"frozen-data verification failed: {path}")
print("Verified frozen evaluation data.")
PY

SYSTEM_INSTRUCTION=$'You are a helpful assistant who is an expert at solving math problems. Solve the following math problem and return the solution in the following format:\n\nStep 1: <step 1>\nStep 2: <step 2>\n.\n.\nStep n: <step n>\n\n#### <Final numerical answer>'
MODEL_ARGS="pretrained=${MODEL},dtype=bfloat16,gpu_memory_utilization=${GPU_MEM_UTIL},max_model_len=${MAX_MODEL_LEN},tensor_parallel_size=${TP},enforce_eager=False,enable_thinking=False,max_gen_toks=${MAX_GEN_TOKS}"

lm_eval --model vllm --model_args "$MODEL_ARGS" --tasks "$TASKS" \
  --batch_size "$BATCH_SIZE" --include_path "$TASK_DIR" --output_path "$OUT_DIR" \
  --apply_chat_template --system_instruction "$SYSTEM_INSTRUCTION" --log_samples
