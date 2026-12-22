#!/usr/bin/env bash
# Study E Phase 5: GRPO on DAPO-Math-17k-Processed from each quintile SFT dose.
#
# Six runs (p00 p20 p40 p60 p80 p100), seed 1, one arm. p00 is RL straight from the raw
# base -- expect reward ~0 and clipped_ratio ~1 there: the base rambles and never boxes.
# That is the documented floor in Studies C and D, not a bug.
#
# BEFORE RUNNING: scripts/run_openr1_ceiling_bisect.sh must have produced
# logs/openr1/ceiling_bisect.md. Pass its largest PASSing value as COMPLETIONS.
#
# Reap is GPU-scoped AND owner-scoped, and wait_gpus gates on FREE memory with a
# timeout. Both are mandatory on this shared box: a user-wide `pkill -f train_grpo`
# silently killed two Study D runs, and a GPU-scoped-only reap would kill another
# user's PIDs. Each concurrent lane needs its own MAIN_PORT (accelerate rendezvous).
#
#   ARM=bs128 GPUS=4,5 COMPLETIONS=8 bash scripts/run_openr1_phase4.sh
# Launch DETACHED:
#   setsid nohup env ARM=bs128 GPUS=4,5 COMPLETIONS=8 MAIN_PORT=29520 \
#     DOSES="p00 p100 p20 p40 p60 p80" bash scripts/run_openr1_phase4.sh >/dev/null 2>&1 &
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # repo root (was hardcoded to the training machine)
ROOT="${ROOT:-/external2/alfred/sft2rl-transition-signal}"   # data / checkpoint root; override with ROOT=...
ARM="${ARM:-bs128}"
TAG="${TAG:-}"
GPUS="${GPUS:?set GPUS, e.g. GPUS=4,5}"
NGPU=$(awk -F, '{print NF}' <<<"$GPUS")
COMPLETIONS="${COMPLETIONS:?set COMPLETIONS from logs/openr1/ceiling_bisect.md}"
# GRPO group size. Overridable, but it must match the NUM_GEN the ceiling bisection was
# run with, and it is written into the generated per-dose config below -- setting it
# here without that write-through would silently keep base.yaml's value.
NUM_GEN="${NUM_GEN:-8}"
MAX_PROMPT=768; MAX_COMPLETION=8192
# Budget by PROMPTS SEEN, not steps, so the run is comparable however the ceiling lands.
TARGET_PROMPTS="${TARGET_PROMPTS:-2000}"
SEED="${SEED:-1}"
LOGDIR="$REPO/logs/openr1"; LOG="$LOGDIR/phase4-$ARM${TAG:+_$TAG}.log"
STATUS="$LOGDIR/STATUS-p4-$ARM${TAG:+_$TAG}"
SWEEP="$REPO/configs/rl/openr1/sweep"; mkdir -p "$SWEEP" "$LOGDIR"
ACCEL="${ACCEL:-$REPO/configs/accelerate/ddp${NGPU}.yaml}"
[ "$NGPU" = "4" ] && ACCEL="${ACCEL_OVERRIDE:-$REPO/configs/accelerate/ddp.yaml}"
export MAIN_PORT="${MAIN_PORT:-29520}"
export PYTHONPATH="$REPO/src" TOKENIZERS_PARALLELISM=false
export PATH="/home/alfred/miniconda3/envs/sft2rl-rl/bin:$PATH"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

# crux-first: p00 (RL-from-base, the headline comparison) and p100 (max SFT) first, so a
# sweep that gets interrupted still answers the main question.
DOSES="${DOSES:-p00 p100 p20 p40 p60 p80}"
NEEDFREE="${NEEDFREE:-100000}"; WAITMAX="${WAITMAX:-7200}"

log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
st(){ echo "$* @ $(date -u +%FT%TZ)" > "$STATUS"; }

mine_on_gpus(){ local g pid owner n=0
  for g in ${GPUS//,/ }; do
    for pid in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      [ -n "$pid" ] || continue
      owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
      [ "$owner" = "$USER" ] && n=$((n+1))
    done
  done; echo "$n"; }
reap(){ local g pid owner
  for g in ${GPUS//,/ }; do
    for pid in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      [ -n "$pid" ] || continue
      owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
      [ "$owner" = "$USER" ] && kill -9 "$pid" 2>/dev/null
    done
  done; sleep 8; }
wait_gpus(){ local ok=0 t0=$SECONDS busy g free
  while [ "$ok" -lt 3 ]; do
    busy=0
    [ "$(mine_on_gpus)" -gt 0 ] && busy=1
    for g in ${GPUS//,/ }; do
      free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
      [ "${free:-0}" -lt "$NEEDFREE" ] && busy=$((busy+1))
    done
    if [ "$busy" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi
    if [ $((SECONDS-t0)) -gt "$WAITMAX" ]; then
      log "WARN: GPUs $GPUS still busy after ${WAITMAX}s (neighbour job?) -- starting anyway"
      return 0
    fi
    sleep 10
  done; }
free_disk(){   # each vLLM engine writes ~230 MB of torch_compile_cache per model dir on /
  local avail; avail=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
  log "disk: ${avail}G free on /"
  if [ "${avail:-0}" -lt 60 ]; then
    log "purging ~/.cache/vllm/torch_compile_cache"
    rm -rf "$HOME/.cache/vllm/torch_compile_cache" 2>/dev/null
    avail=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
  fi
  if [ "${avail:-0}" -lt 40 ]; then
    log "ABORT: only ${avail}G free on /"; st "P4 ABORT (disk ${avail}G)"; exit 1
  fi
}

if (( COMPLETIONS % NUM_GEN != 0 )); then
  echo "COMPLETIONS=$COMPLETIONS must be a multiple of num_generations=$NUM_GEN" >&2; exit 1
fi
if (( COMPLETIONS % NGPU != 0 )); then
  echo "COMPLETIONS=$COMPLETIONS must divide across $NGPU GPUs" >&2; exit 1
fi
PD=$(( COMPLETIONS / NGPU ))
PROMPTS_PER_STEP=$(( COMPLETIONS / NUM_GEN ))
MAX_STEPS=$(( (TARGET_PROMPTS + PROMPTS_PER_STEP - 1) / PROMPTS_PER_STEP ))
GEN_TOKENS=$(( COMPLETIONS * (MAX_PROMPT + MAX_COMPLETION) ))

log "======== Study E Phase 5 START [arm=$ARM tag=${TAG:-none} gpus=$GPUS port=$MAIN_PORT] ========"
log "completions/step=$COMPLETIONS (per_device=$PD x $NGPU) = $PROMPTS_PER_STEP prompt(s)/step"
log "gen-batch tokens=$GEN_TOKENS; max_steps=$MAX_STEPS for ~$TARGET_PROMPTS prompts seen"
log "doses: $DOSES"

for L in $DOSES; do
  if [ "$L" = "p00" ]; then POLICY="$ROOT/merged/openr1-p00"; NAME="rl-openr1-p00-s$SEED"
  else POLICY="$ROOT/merged/openr1-$ARM-$L"; NAME="rl-openr1-$ARM-$L-s$SEED"; fi
  RUNDIR="$ROOT/runs_rl/$NAME"

  [ -f "$POLICY/config.json" ] || { log "$L policy missing ($POLICY) -> skip"; continue; }
  [ -f "$RUNDIR/final_metrics.json" ] && { log "$NAME already done -> skip"; continue; }

  CFG="$SWEEP/${ARM}-${L}-s${SEED}.yaml"
  cat > "$CFG" <<YAML
# AUTO-GENERATED by run_openr1_phase4.sh. Dose $L of arm $ARM, seed $SEED.
defaults: ../base.yaml
model:
  path: $POLICY
grpo:
  seed: $SEED
  num_generations: $NUM_GEN
  # $COMPLETIONS completions/step = $PROMPTS_PER_STEP prompt(s) x group $NUM_GEN.
  # gen-batch = $COMPLETIONS x ($MAX_PROMPT + $MAX_COMPLETION) = $GEN_TOKENS tokens,
  # the largest that survived scripts/run_openr1_ceiling_bisect.sh.
  per_device_train_batch_size: $PD
  # budgeted by PROMPTS SEEN (~$TARGET_PROMPTS) so runs stay comparable across ceilings
  max_steps: $MAX_STEPS
output:
  run_name: $NAME
YAML

  st "GRPO $NAME"; log "GRPO $NAME start (policy=$POLICY)"
  reap; wait_gpus; free_disk
  CUDA_VISIBLE_DEVICES="$GPUS" ACCEL_CONFIG="$ACCEL" MAIN_PORT="$MAIN_PORT" \
    bash "$REPO/scripts/run_grpo.sh" "$CFG" >> "$LOGDIR/grpo_${ARM}-${L}-s${SEED}.log" 2>&1
  reap

  if [ -f "$RUNDIR/final_metrics.json" ]; then
    R=$(python3 -c "import json;m=json.load(open('$RUNDIR/final_metrics.json'))['metrics'];print(f\"reward={m['eval_reward']:.4f} term_len={m.get('eval_completions/mean_terminated_length',0):.0f} clip={m.get('eval_completions/clipped_ratio',0):.3f}\")" 2>/dev/null || echo "")
    log "$NAME DONE  $R"
  else
    log "$NAME FAILED (see $LOGDIR/grpo_${ARM}-${L}-s${SEED}.log)"
  fi
done
log "======== Study E Phase 5 COMPLETE [arm=$ARM tag=${TAG:-none}] ========"; st "P4 $ARM done"
