#!/usr/bin/env bash
# Embedding sidecars for every math-gsm dose -> gen/<dose>.json.embeddings.npz, which is
# what turns the UMPIRE columns in the curves from None into numbers.
#
#   setsid nohup bash scripts/math_gsm/run_embed_all.sh > /dev/null 2>&1 &
#
# ENCODER: each dose embeds ITSELF (embed_completions.py's default -- --policy falls back
# to the policy recorded in the dose's summary JSON). Every dose therefore embeds in its
# own representation space, so a dose-to-dose move is partly the encoder moving; the
# script records that as meta.cross_dose_comparable. This matches the openr1 setup and is
# a deliberate choice, not the script's default winning by accident.
#
# RESUMABLE: the npz is the sentinel. A dose whose npz exists is skipped.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"; cd "$REPO"

ROOT=${DATA_ROOT:-/home/daohieu/maplecg_nfs_public/alfred/sft2rl-transition-signal/math-gsm}
SEED=${SEED:-1}
if [ "$SEED" = "1" ]; then G=$ROOT; else G=$ROOT/seed$SEED; fi
PY=${PY:-/home/daohieu/maplecg_nfs/miniconda3/envs/agentic_uq/bin/python}
PROBE=${PROBE:-rl}
GEN=$G/$([ "$PROBE" = "sft" ] && echo gen_sft || echo gen); LOGS=$GEN/logs; mkdir -p "$LOGS"
export PYTHONPATH=$REPO/outputs/mathverify_min:$REPO/src
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

if [ -z "${GPUS:-}" ]; then
  GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
         | awk -F', ' '$2 < 1000 {printf "%s ", $1}')
fi
[ -z "${GPUS// /}" ] && { echo "no idle GPUs"; exit 1; }
echo "$(hostname -s) gpus:[$GPUS]"

QUEUE=$GEN/.equeue.$$; LOCK=$GEN/.elock.$$; : > "$LOCK"
for f in "$GEN"/*.completions.jsonl.gz; do
  d=$(basename "$f"); d=${d%%.json.completions.jsonl.gz}
  [ -f "$GEN/$d.json.embeddings.npz" ] && continue
  echo "$d"
done > "$QUEUE"
echo "queued $(wc -l < "$QUEUE") doses"

pop() {
  exec 9>"$LOCK"; flock 9
  local l; l=$(head -n1 "$QUEUE"); [ -n "$l" ] && sed -i '1d' "$QUEUE"
  flock -u 9; exec 9>&-; echo "$l"
}
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' '; }

lane() {
  local gpu=$1 d waited=0
  while :; do                       # do not take work on a GPU another user holds
    [ "$(gpu_free "$gpu")" -ge 12000 ] && break
    [ "$waited" -ge 600 ] && { echo "gpu$gpu: still busy, releasing lane"; return 0; }
    sleep 60; waited=$((waited+60))
  done
  while :; do
    d=$(pop); [ -z "$d" ] && break
    echo "[$(date +%H:%M:%S)] gpu$gpu: $d"
    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/embed_completions.py \
      "$GEN/$d.json.completions.jsonl.gz" --checkpoint_every 0 --overwrite \
      > "$LOGS/$d.embed.log" 2>&1
    if [ -f "$GEN/$d.json.embeddings.npz" ]; then echo "[$(date +%H:%M:%S)] gpu$gpu: $d OK"
    else echo "[$(date +%H:%M:%S)] gpu$gpu: $d FAILED"; tail -4 "$LOGS/$d.embed.log"; fi
  done
}
for g in $GPUS; do lane "$g" & done
wait
rm -f "$QUEUE" "$LOCK"
echo "[$(date +%H:%M:%S)] EMBEDDINGS: $(ls "$GEN"/*.embeddings.npz 2>/dev/null | wc -l)/21"
