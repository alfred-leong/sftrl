#!/usr/bin/env bash
# Study E Phase 6: held-out math benchmarks for the 8 models of this run.
#
#   MATH-500 (500)  + Minerva (272)  -> GREEDY, large enough to be stable
#   AIME-2024 (30) + AIME-2025 (30) + AMC-2023 (40) -> avg@8 @ temp 0.6 / top_p 0.95
#
# Every prompt carries paper_prompts.OPENR1_SYSTEM via --system_instruction, so the eval
# prompt is byte-identical to the SFT target and the GRPO rollout. The task YAMLs supply
# only the bare problem as the user turn.
#
#   ARM=bs128 GPUS=6 bash scripts/run_openr1_phase5.sh
# Launch DETACHED:
#   setsid nohup env ARM=bs128 GPUS=6 bash scripts/run_openr1_phase5.sh >/dev/null 2>&1 &
#
# Resumable on results-file presence. Prefer ONE verifiably-idle GPU over spreading
# across contended ones: Study D lost an eval to a neighbour taking 47 GB mid-run while
# lm-eval had asked for 85% of the card.
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # repo root (was hardcoded to the training machine)
ROOT="${ROOT:-/external2/alfred/sft2rl-transition-signal}"   # data / checkpoint root; override with ROOT=...
ARM="${ARM:-bs128}"
SEED="${SEED:-1}"
OUTROOT="${OUTROOT:-$ROOT/eval/downstream-openr1}"
LOGDIR="$REPO/logs/openr1"; LOG="$LOGDIR/phase5-$ARM.log"; STATUS="$LOGDIR/STATUS-p5-$ARM"
mkdir -p "$OUTROOT" "$LOGDIR"
export CUDA_VISIBLE_DEVICES="${GPUS:?set GPUS, e.g. GPUS=6}"
export TP="${TP:-1}"
export MAX_GEN_TOKS="${MAX_GEN_TOKS:-8192}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-10240}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
# Qwen3-4B-Base + ChatML has no thinking mode, so ENABLE_THINKING stays False and the
# template injects nothing. The <think> block comes from the SFT data itself.
export ENABLE_THINKING="${ENABLE_THINKING:-False}"
TASKS="${TASKS:-openr1_math500,openr1_minerva,openr1_aime2024,openr1_aime2025,openr1_amc23}"

# The system prompt, read from the single source of truth rather than duplicated here.
SYSTEM_INSTRUCTION=$(PYTHONPATH="$REPO/src" python3 -c \
  'from sft2rl.paper_prompts import OPENR1_SYSTEM; print(OPENR1_SYSTEM, end="")')
export SYSTEM_INSTRUCTION
[ -n "$SYSTEM_INSTRUCTION" ] || { echo "could not read OPENR1_SYSTEM" >&2; exit 1; }

log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
st(){ echo "$* @ $(date -u +%FT%TZ)" > "$STATUS"; }
has_results(){ compgen -G "$1/**/results*.json" >/dev/null 2>&1 || compgen -G "$1/results*.json" >/dev/null 2>&1; }
reap(){ local g pid owner
  for g in ${CUDA_VISIBLE_DEVICES//,/ }; do
    for pid in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      [ -n "$pid" ] || continue
      owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
      [ "$owner" = "$USER" ] && kill -9 "$pid" 2>/dev/null
    done
  done; sleep 6; }
shopt -s globstar nullglob

# label -> merged model dir. base and the RL-from-base endpoint are arm-independent.
LABELS_SPEC="${LABELS_SPEC:-
base:$ROOT/merged/openr1-p00
sft-$ARM-p100:$ROOT/merged/openr1-$ARM-p100
rl-p00:$ROOT/merged/rl-openr1-p00-s$SEED
rl-$ARM-p20:$ROOT/merged/rl-openr1-$ARM-p20-s$SEED
rl-$ARM-p40:$ROOT/merged/rl-openr1-$ARM-p40-s$SEED
rl-$ARM-p60:$ROOT/merged/rl-openr1-$ARM-p60-s$SEED
rl-$ARM-p80:$ROOT/merged/rl-openr1-$ARM-p80-s$SEED
rl-$ARM-p100:$ROOT/merged/rl-openr1-$ARM-p100-s$SEED
}"

log "======== Study E Phase 6 START (arm=$ARM gpus=$CUDA_VISIBLE_DEVICES) ========"
log "tasks=$TASKS max_gen_toks=$MAX_GEN_TOKS max_model_len=$MAX_MODEL_LEN tp=$TP"

for SPEC in $LABELS_SPEC; do
  LABEL="${SPEC%%:*}"; MODEL="${SPEC#*:}"
  OUT="$OUTROOT/$LABEL"
  if has_results "$OUT"; then log "$LABEL already evaluated -> skip"; continue; fi
  if [ ! -f "$MODEL/config.json" ]; then log "$LABEL model missing ($MODEL) -> skip"; continue; fi

  st "eval $LABEL"; log "$LABEL start (model=$MODEL)"
  reap
  bash "$REPO/scripts/run_lm_eval.sh" "$MODEL" "$OUT" "$TASKS" >> "$LOG" 2>&1
  reap
  if has_results "$OUT"; then log "$LABEL DONE"; else log "$LABEL FAILED"; fi
done

log "aggregating"
PYTHONPATH="$REPO/src" python3 "$REPO/scripts/analyze_openr1_bench.py" --outroot "$OUTROOT" >> "$LOG" 2>&1
log "======== Study E Phase 6 COMPLETE (arm=$ARM) ========"; st "P5 $ARM done"
