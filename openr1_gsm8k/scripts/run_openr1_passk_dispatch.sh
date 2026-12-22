#!/usr/bin/env bash
# Hand each remaining pass@k dose to a GPU as that GPU frees up.
#
# WHY THIS EXISTS. run_openr1_passk.sh takes a fixed DOSES list per invocation, so the
# work has to be partitioned up front -- and the doses are wildly uneven. p00 is the raw
# base, never terminates, and runs every one of its 10,000 sequences to the 8192 cap
# (~82M tokens); the high doses terminate early and cost far less. A static split leaves
# the p00 lane idle for hours while another lane still has two doses queued.
#
# Each entry below is "<gpu>:<dose>", launched only once the PREREQ dose's output JSON
# appears -- i.e. once that GPU's current work is done. One dose per invocation, so no
# runner ever advances into a dose another lane might also take.
#
# WHY NOT just give a lane a longer DOSES list: the skip sentinel is output-file
# presence, which only knows about FINISHED doses, not in-flight ones. Two lanes whose
# lists overlapped would both see a missing JSON and both generate it, racing on the
# same output path. Partitioning here, one dose per launch, is what keeps that
# impossible.
#
#   setsid nohup bash scripts/run_openr1_passk_dispatch.sh >/dev/null 2>&1 &
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # repo root (was hardcoded to the training machine)
ROOT="${ROOT:-/external2/alfred/sft2rl-transition-signal}"   # data / checkpoint root; override with ROOT=...
OUT="$ROOT/eval/openr1/passk"
LOG="$REPO/logs/openr1/passk-dispatch.log"
ARM=bs128
POLL="${POLL:-60}"

log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }

json_for(){ [ "$1" = "p00" ] && echo "$OUT/p00.json" || echo "$OUT/$ARM-$1.json"; }

# "<gpu> <dose-to-run> <dose-it-waits-on> <tag>"
QUEUE=(
  "2 p100 p00  d"   # GPU 2 takes p100 once p00 finishes  (was lane a, 1 dose)
  "5 p80  p60  e"   # GPU 5 takes p80  once p60 finishes  (lane c's loop was stopped)
)

log "======== dispatch START (${#QUEUE[@]} queued) ========"
# Each entry waits in its OWN background subshell. Doing this in a plain loop would
# serialise the waits: the p80/p60 entry could not start until the p00 wait returned,
# so if p60 finished first (likely -- high doses terminate, p00 never does) its GPU
# would sit idle behind an unrelated wait.
dispatch_one(){
  local GPU DOSE PREREQ TAG
  read -r GPU DOSE PREREQ TAG <<<"$1"
  local PJ DJ USED
  PJ=$(json_for "$PREREQ"); DJ=$(json_for "$DOSE")
  if [ -f "$DJ" ]; then log "$DOSE already done -> skip"; return 0; fi
  log "waiting for $PREREQ ($PJ) before starting $DOSE on gpu$GPU"
  while [ ! -f "$PJ" ]; do
    sleep "$POLL"
    # If the prereq's process died without producing its JSON, waiting forever is
    # worse than saying so -- but do NOT auto-launch, since a half-written dose
    # needs a human look. Just keep logging that we are still blocked.
  done
  # The prereq JSON appears the instant its python writes it, but that process may
  # still be tearing down its vLLM engine and holding GPU memory. Wait for the card
  # to actually drain before starting a 130GB engine on it.
  log "$PREREQ done; waiting for gpu$GPU to drain"
  for _ in $(seq 1 60); do
    USED=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)
    [ "${USED:-999999}" -lt 5000 ] && break
    sleep 15
  done
  log "launching $DOSE on gpu$GPU (tag=$TAG)"
  setsid nohup env ARM="$ARM" GPUS="$GPU" DOSES="$DOSE" TAG="$TAG" \
    bash "$REPO/scripts/run_openr1_passk.sh" >/dev/null 2>&1 < /dev/null &
}

for entry in "${QUEUE[@]}"; do
  dispatch_one "$entry" &
  sleep 1
done
wait
log "======== dispatch COMPLETE (all queued doses launched) ========"
