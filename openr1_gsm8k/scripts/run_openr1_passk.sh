#!/usr/bin/env bash
# Study E Phase 4: pass@100 on the frozen 100-prompt DAPO probe set, for every quintile
# SFT checkpoint of one arm (plus the shared raw-base p00).
#
# 100 prompts x 100 samples = 10,000 generations per policy, at up to 8192 tokens and
# temperature 1.0 / top_p 1.0 -- the SAME sampling GRPO will use, because this metric is
# a proxy for the learnable signal available to GRPO, not a benchmark score.
#
# One vLLM process per policy so the GPU is freed cleanly between doses. Resumable on
# OUTPUT-FILE presence, never on a log string (Study C: logs are append-only across
# invocations, so a stale "COMPLETE" fired early and raced two sweeps onto one GPU).
#
#   ARM=bs128 GPUS=6 bash scripts/run_openr1_passk.sh
# Launch DETACHED:
#   setsid nohup env ARM=bs128 GPUS=6 bash scripts/run_openr1_passk.sh >/dev/null 2>&1 &
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # repo root (was hardcoded to the training machine)
ROOT="${ROOT:-/external2/alfred/sft2rl-transition-signal}"   # data / checkpoint root; override with ROOT=...
ARM="${ARM:-bs128}"
MERGED="$ROOT/merged"
OUT="$ROOT/eval/openr1/passk"
PROBE="$ROOT/rl_data-openr1/passk_probe"
LOGDIR="$REPO/logs/openr1"
# ${TAG:+-$TAG} keeps parallel lanes from interleaving into one log / clobbering one
# STATUS file. Unset TAG reproduces the original single-lane paths exactly.
LOG="$LOGDIR/passk-$ARM${TAG:+-$TAG}.log"; STATUS="$LOGDIR/STATUS-passk-$ARM${TAG:+-$TAG}"
PY_RL=/home/alfred/miniconda3/envs/sft2rl-rl/bin/python
# Which doses this invocation owns. Default = all six, sequential on one GPU.
#
# To run LANES IN PARALLEL, give each invocation a DISJOINT dose list and a disjoint
# GPUS, plus its own TAG so the lanes do not overwrite each other's log/STATUS:
#   for spec in "2:p00:a" "3:p20 p40:b" "4:p60 p80:c" "5:p100:d"; do ...
# Disjoint dose lists are REQUIRED, not tidiness: the skip sentinel is checked when a
# dose starts, so two lanes launched together would both see a missing JSON and both
# generate the same dose. Disjoint GPUS is likewise required -- reap() kills our own
# PIDs on its own GPUs, which would take out a sibling lane sharing a card.
DOSES="${DOSES:-p00 p20 p40 p60 p80 p100}"
TAG="${TAG:-}"
N="${N:-100}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
MAX_PROMPT="${MAX_PROMPT:-768}"      # matches configs/rl/openr1/base.yaml
MAX_MODEL_LEN="${MAX_MODEL_LEN:-9216}"
TP="${TP:-1}"
mkdir -p "$OUT" "$LOGDIR"
export PYTHONPATH="$REPO/src" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${GPUS:?set GPUS, e.g. GPUS=6}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"; export PATH="$CUDA_HOME/bin:$PATH"
# The env's bin must be on PATH for flashinfer's JIT sampling-kernel build; without it
# vLLM engine init dies with FileNotFoundError: 'ninja' (Study D lesson).
export PATH="/home/alfred/miniconda3/envs/sft2rl-rl/bin:$PATH"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
st(){ echo "$* @ $(date -u +%FT%TZ)" > "$STATUS"; }
# Kill only OUR processes on OUR GPUs. This box is shared: a GPU-scoped-only reap would
# kill other users' PIDs, and a user-wide `pkill -f EngineCore` would kill our own other
# lanes (that collision silently killed two Study D runs).
reap(){
  for g in ${CUDA_VISIBLE_DEVICES//,/ }; do
    for pid in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      [ -z "$pid" ] && continue
      owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
      [ "$owner" = "$USER" ] && kill -9 "$pid" 2>/dev/null
    done
  done
  sleep 6
}

[ -d "$PROBE" ] || { log "no probe set at $PROBE -> run scripts/build_passk_probe_set.py"; st "ABORT no probe set"; exit 1; }

log "======== Study E pass@$N START (arm=$ARM gpus=$CUDA_VISIBLE_DEVICES) ========"
log "probe=$PROBE n=$N max_tokens=$MAX_TOKENS max_model_len=$MAX_MODEL_LEN tp=$TP"

for L in $DOSES; do
  # p00 is the raw base: arm-independent, merged once, scored once.
  if [ "$L" = "p00" ]; then POL="$MERGED/openr1-p00"; JSON="$OUT/p00.json"
  else POL="$MERGED/openr1-$ARM-$L"; JSON="$OUT/$ARM-$L.json"; fi

  [ -f "$JSON" ] && { log "$L exists ($JSON) -> skip"; continue; }
  [ -f "$POL/config.json" ] || { log "$L policy missing ($POL) -> skip"; continue; }

  st "pass@$N $ARM $L"; log "$L start (policy=$POL)"
  $PY_RL "$REPO/scripts/probe_learnability.py" "$POL" "$JSON" \
      --n "$N" --tp "$TP" --scorer math --source math_dapo_proc --val_dir "$PROBE" \
      --max_tokens "$MAX_TOKENS" --max_prompt_tokens "$MAX_PROMPT" \
      --max_model_len "$MAX_MODEL_LEN" >> "$LOG" 2>&1
  reap
  if [ -f "$JSON" ]; then
    P=$(python3 -c "import json;print(json.load(open('$JSON'))['pass_at_k']['$N'])" 2>/dev/null || echo '?')
    log "$L DONE  pass@$N=$P"
  else
    log "$L FAILED"
  fi
done
log "======== Study E pass@$N COMPLETE (arm=$ARM) ========"; st "pass@$N $ARM done"
