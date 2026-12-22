#!/usr/bin/env bash
# Study E orchestrator: SFT -> merge -> pass@100 -> GRPO -> held-out benchmarks, for one
# batch-size arm. Every phase is individually resumable, so this is safe to re-run.
#
#   setsid nohup env ARM=bs128 SFT_GPUS=4,5,6,7 RL_GPUS=4,5 EVAL_GPUS=6 \
#     bash scripts/run_openr1_pipeline.sh >/dev/null 2>&1 &
#
# PHASE 5a IS A HUMAN GATE. The ceiling bisection runs automatically, but the pipeline
# STOPS afterwards unless COMPLETIONS is set: at 768+8192 tokens per sequence the
# documented ~98k stall ceiling allows only ~8 completions/step, which is one GRPO group
# per optimizer step. That is a materially noisier regime than Studies B-D and is worth a
# human look at logs/openr1/ceiling_bisect.md before 6 long runs are committed.
# Re-run this script with COMPLETIONS=<n> to continue from Phase 5.
#
# Phase 0/1 (data build + contamination) are NOT here on purpose -- they are one-time,
# already done, and their outputs are frozen (logs/openr1/frozen.md).
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # repo root (was hardcoded to the training machine)
ARM="${ARM:-bs128}"
SFT_GPUS="${SFT_GPUS:?set SFT_GPUS (2, 4 or 8 GPUs)}"
RL_GPUS="${RL_GPUS:-$SFT_GPUS}"
EVAL_GPUS="${EVAL_GPUS:-${RL_GPUS%%,*}}"
LOGDIR="$REPO/logs/openr1"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/pipeline-$ARM.log"; STATUS="$LOGDIR/STATUS-pipeline-$ARM"

log(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
st(){ echo "$* @ $(date -u +%FT%TZ)" > "$STATUS"; }

log "======== Study E pipeline START (arm=$ARM) ========"
log "SFT_GPUS=$SFT_GPUS  RL_GPUS=$RL_GPUS  EVAL_GPUS=$EVAL_GPUS"

st "phase 2: SFT"
log "--- Phase 2: SFT ($ARM) ---"
ARM="$ARM" GPUS="$SFT_GPUS" bash "$REPO/scripts/run_openr1_sft.sh" || { log "SFT failed"; st "FAILED at SFT"; exit 1; }

st "phase 3: merge"
log "--- Phase 3: quintile merge ---"
ARM="$ARM" bash "$REPO/scripts/run_openr1_phase3.sh" || { log "merge failed"; st "FAILED at merge"; exit 1; }

st "phase 4: pass@100"
log "--- Phase 4: pass@100 on the frozen probe set ---"
ARM="$ARM" GPUS="$EVAL_GPUS" bash "$REPO/scripts/run_openr1_passk.sh"
PYTHONPATH="$REPO/src" python3 "$REPO/scripts/analyze_openr1_passk.py" --arms "$ARM" 2>&1 | tee -a "$LOG"

st "phase 5a: ceiling bisection"
log "--- Phase 5a: generation-batch ceiling bisection ---"
if [ ! -f "$LOGDIR/ceiling_bisect.md" ]; then
  GPUS="$RL_GPUS" bash "$REPO/scripts/run_openr1_ceiling_bisect.sh" 2>&1 | tee -a "$LOG"
else
  log "ceiling_bisect.md exists -> skip (delete it to re-measure)"
fi

if [ -z "${COMPLETIONS:-}" ]; then
  log "HUMAN GATE: read $LOGDIR/ceiling_bisect.md, then re-run with COMPLETIONS=<n> to"
  log "continue into Phase 5 (GRPO) and Phase 6 (held-out benchmarks)."
  st "WAITING on human: set COMPLETIONS from ceiling_bisect.md"
  exit 0
fi

st "phase 5: GRPO"
log "--- Phase 5: GRPO, 6 doses (COMPLETIONS=$COMPLETIONS) ---"
ARM="$ARM" GPUS="$RL_GPUS" COMPLETIONS="$COMPLETIONS" \
  bash "$REPO/scripts/run_openr1_phase4.sh" || { log "GRPO failed"; st "FAILED at GRPO"; exit 1; }

st "phase 6: held-out benchmarks"
log "--- Phase 6: held-out benchmarks ---"
ARM="$ARM" GPUS="$EVAL_GPUS" bash "$REPO/scripts/run_openr1_phase5.sh"

log "======== Study E pipeline COMPLETE (arm=$ARM) ========"; st "pipeline done"
