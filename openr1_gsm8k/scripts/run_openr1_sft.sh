#!/usr/bin/env bash
# Study E Phase 2: SFT Qwen3-4B-Base on Elliott/Openr1-Math-46k-8192 at max_seq_len 8192.
# Produces ~22 token-interval checkpoints -> the dose axis for the pass@100 probe.
#
# Parameterized by ARM so the deferred batch-size arms need no script change:
#   ARM=bs128 GPUS=4,5,6,7  bash scripts/run_openr1_sft.sh
#
# Launch DETACHED (harness background tasks get SIGTERM'd when the session stops):
#   setsid nohup env ARM=bs128 GPUS=4,5,6,7 bash scripts/run_openr1_sft.sh >/dev/null 2>&1 &
#
# GPU-COUNT CONSTRAINT: per_device_train_batch_size is 2 and must stay 2 across arms,
# so per_device * n_gpus has to divide 32 for the bs032 arm to be expressible =>
# 2, 4, 8 or 16 GPUs. ddp3.yaml (3 GPUs) will NOT work. Each arm's grad_accum assumes
# 4 GPUs; on 2 GPUs double it, on 8 halve it. train.py's expected_global_batch assert
# aborts the run rather than silently training a different experiment.
set -uo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # repo root (was hardcoded to the training machine)
ROOT="${ROOT:-/external2/alfred/sft2rl-transition-signal}"   # data / checkpoint root; override with ROOT=...
ARM="${ARM:-bs128}"
GPUS="${GPUS:?set GPUS, e.g. GPUS=4,5,6,7}"
NGPU=$(awk -F, '{print NF}' <<<"$GPUS")
case "$NGPU" in
  2) DEFAULT_ACCEL=ddp2.yaml ;;
  4) DEFAULT_ACCEL=ddp.yaml ;;   # historical name for the 4-GPU config
  8) DEFAULT_ACCEL=ddp8.yaml ;;
  *) echo "ERROR: $NGPU GPUs. per_device=2 x n_gpus must divide 32 (the bs032 arm)," \
          "so use 2, 4, 8 or 16 GPUs -- not $NGPU." >&2; exit 1 ;;
esac
ACCEL_CONFIG="${ACCEL_CONFIG:-$REPO/configs/accelerate/$DEFAULT_ACCEL}"

CFG="$REPO/configs/sft/openr1/${ARM}.yaml"
OUTDIR="$ROOT/runs-openr1/${ARM}"
LOGDIR="$REPO/logs/openr1"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/sft-${ARM}.log"; STATUS="$LOGDIR/STATUS-sft-${ARM}"

st(){ echo "$* @ $(date -u +%FT%TZ)" > "$STATUS"; }
log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }

[ -f "$CFG" ] || { echo "no config $CFG" >&2; exit 1; }
[ -f "$ACCEL_CONFIG" ] || { echo "no accelerate config $ACCEL_CONFIG" >&2; exit 1; }

if [ -d "$OUTDIR/checkpoint-final" ]; then
  log "SFT $ARM already done -> skip"; st "SFT $ARM done"; exit 0
fi

# Hold the GLOBAL batch fixed by deriving grad_accum from the GPU count, instead of
# baking a 4-GPU assumption into the arm configs. per_device stays 2 for every arm.
# expected_global_batch in the config still aborts the run if this arithmetic and the
# real world disagree -- the override is a convenience, not the safety net.
# Leading digits only, so variant arms like bs128head (= the bs128 batch with a
# trainable lm_head) still resolve to their global batch instead of dying in the
# arithmetic. 10# forces base 10 so "032" is 32, not octal.
GLOBAL_BATCH="${ARM#bs}"; GLOBAL_BATCH="${GLOBAL_BATCH%%[!0-9]*}"
[ -n "$GLOBAL_BATCH" ] || { echo "ERROR: cannot read a global batch from ARM=$ARM" >&2; exit 1; }
GLOBAL_BATCH=$((10#$GLOBAL_BATCH))
PER_DEVICE=2
if (( GLOBAL_BATCH % (PER_DEVICE * NGPU) != 0 )); then
  echo "ERROR: global batch $GLOBAL_BATCH is not divisible by per_device $PER_DEVICE x $NGPU GPUs" >&2
  exit 1
fi
GA=$(( GLOBAL_BATCH / (PER_DEVICE * NGPU) ))

log "======== Study E SFT START (arm=$ARM gpus=$GPUS accel=$(basename "$ACCEL_CONFIG")) ========"
log "global batch $GLOBAL_BATCH = per_device $PER_DEVICE x grad_accum $GA x $NGPU GPUs"
st "SFT $ARM training"

# Reap only OUR OWN stray procs, and only on the GPUs this run was allocated. This box
# is shared -- never pkill by process name alone (a user-wide `pkill -f sft2rl.rl.train_grpo`
# silently killed two of Study D's runs), and never touch PIDs belonging to another user.
# Matching by name alone was also killing our OWN lanes on other cards, so scope by GPU:
# same reap() as run_openr1_passk.sh / phase4 / phase5.
reap(){ local g pid owner
  for g in ${GPUS//,/ }; do
    for pid in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      [ -n "$pid" ] || continue
      owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
      [ "$owner" = "$USER" ] && kill -9 "$pid" 2>/dev/null
    done
  done; sleep 8; }
reap

CUDA_VISIBLE_DEVICES="$GPUS" ACCEL_CONFIG="$ACCEL_CONFIG" \
  bash "$REPO/scripts/run_sft.sh" "$CFG" \
    --set "train.gradient_accumulation_steps=$GA" \
    ${MAX_STEPS:+--set "train.max_steps=$MAX_STEPS"} \
    ${EXTRA_SET:-} >> "$LOG" 2>&1

if [ -d "$OUTDIR/checkpoint-final" ]; then
  N=$(python3 -c "import json;print(len(json.load(open('$OUTDIR/manifest.json'))['checkpoints']))" 2>/dev/null || echo '?')
  log "SFT $ARM DONE ($N token-interval checkpoints)"; st "SFT $ARM done ($N ckpts)"
else
  log "SFT $ARM FAILED (see $LOG)"; st "SFT $ARM FAILED"; exit 1
fi
