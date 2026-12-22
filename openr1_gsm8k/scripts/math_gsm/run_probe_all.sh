#!/usr/bin/env bash
# Probe every math-gsm dose (p00 + 20 SFT checkpoints) on the frozen RL-data-64 probe
# set at the RL sampling parameters.
#
#   setsid nohup bash scripts/math_gsm/run_probe_all.sh > /dev/null 2>&1 &
#   GPUS="1 2" N=16 bash scripts/math_gsm/run_probe_all.sh       # smaller slice
#   DOSES="p00 ck11" bash scripts/math_gsm/run_probe_all.sh      # redo two
#
# RESUMABLE: the summary JSON is the sentinel and is written last, so a dose that died
# mid-generation is retried rather than skipped.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"; cd "$REPO"

ROOT=${DATA_ROOT:-/home/daohieu/maplecg_nfs_public/alfred/sft2rl-transition-signal/math-gsm}
SEED=${SEED:-1}
if [ "$SEED" = "1" ]; then G=$ROOT; else G=$ROOT/seed$SEED; fi
PY=${PY:-/home/daohieu/maplecg_nfs/miniconda3/envs/agentic_uq/bin/python}
N=${N:-64}
MAX_TOKENS=${MAX_TOKENS:-768}       # smoke test: terminated_frac 0.996 at 512
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1536}
TOPK=${TOPK:-20}
CHUNK=${CHUNK:-8}
MEMUTIL=${MEMUTIL:-0.35}            # a 0.6B policy does not need 0.9 of an L40
# PROBE selects which frozen prompt set to generate on. Both are 64 held-out prompts
# with the same system message, but they are DISJOINT corpora: RL-data is
# math_tulu_grade, SFT-data is gsm8k_orig, with zero overlapping user prompts.
PROBE=${PROBE:-rl}
if [ "$PROBE" = "sft" ]; then
  VAL=$ROOT/data/SFT-probe-64.jsonl; SRC=gsm8k_orig;      DEFOUT=$G/gen_sft
else
  VAL=$ROOT/data/RL-data-64.jsonl;   SRC=math_tulu_grade; DEFOUT=$G/gen
fi
OUT=${OUT_DIR:-$DEFOUT}; LOGS=$OUT/logs
mkdir -p "$OUT" "$LOGS"

# The FULL mathverifylib bundles regex/nltk built for another interpreter and shadows
# this env's working copies -- under agentic_uq that surfaces as an empty ANTLR version
# string and math_verify silently scoring every completion 0.0. mathverify_min symlinks
# only what this env actually lacks. math_reward grades in a `sys.executable -c`
# subprocess that swallows every exception as 0.0, so a broken import here does not
# raise: it just makes every score wrong. Verified before use, do not "simplify".
export PYTHONPATH=$REPO/outputs/mathverify_min:$REPO/src
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/home/daohieu/maplecg_nfs_public/daohieu/cache/vllm/$(hostname -s)}
mkdir -p "$VLLM_CACHE_ROOT" || { echo "cannot create VLLM_CACHE_ROOT"; exit 1; }
avail=$(df -Pk "$VLLM_CACHE_ROOT" | awk 'NR==2{print $4}')
[ "${avail:-0}" -lt 2097152 ] && { echo "under 2GB free at $VLLM_CACHE_ROOT"; exit 1; }
[ -f "$VAL" ] || { echo "no probe set at $VAL"; exit 1; }

# Only claim GPUs that are actually idle. This is a shared box; another user's job must
# never be crowded out, and vLLM's allocator fails at init rather than degrading if the
# memory is not there.
if [ -z "${GPUS:-}" ]; then
  GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
         | awk -F', ' '$2 < 1000 {printf "%s ", $1}')
fi
[ -z "${GPUS// /}" ] && { echo "no idle GPUs"; exit 1; }
echo "probe=$PROBE  src=$SRC  gpus:[$GPUS]  n=$N  out=$OUT"

QUEUE=$OUT/.queue.$$; LOCK=$OUT/.lock.$$; : > "$LOCK"
{
  [ -d "$G/merged/p00" ] && echo "p00 $G/merged/p00"
  for c in $(ls "$G/merged" | grep '^ck' | sort -t k -k2 -n); do echo "$c $G/merged/$c"; done
} | {
  if [ -n "${DOSES:-}" ]; then
    while read -r line; do
      for d in $DOSES; do [ "${line%% *}" = "$d" ] && echo "$line"; done
    done
  else cat; fi
} > "$QUEUE"
echo "queued $(wc -l < "$QUEUE") doses -> $OUT"

pop() {
  exec 9>"$LOCK"; flock 9
  local line; line=$(head -n1 "$QUEUE"); [ -n "$line" ] && sed -i '1d' "$QUEUE"
  flock -u 9; exec 9>&-; echo "$line"
}

# Free MiB on one GPU, as an integer.
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' '; }

lane() {
  local gpu=$1 line dose pol free need waited
  # Need the engine budget plus headroom. A lane whose GPU is taken by ANOTHER USER must
  # not pop doses: vLLM refuses to start, the dose is marked failed, and the queue drains
  # in seconds without generating anything. Check BEFORE taking work, and give up the
  # lane rather than the dose.
  need=$(awk -v u="$MEMUTIL" 'BEGIN{printf "%d", u*46068 + 2000}')
  waited=0
  while :; do
    free=$(gpu_free "$gpu")
    [ "${free:-0}" -ge "$need" ] && break
    [ "$waited" -ge 600 ] && { echo "[$(date +%H:%M:%S)] gpu$gpu: only ${free}MiB free (need ${need}MiB) after ${waited}s -- releasing lane"; return 0; }
    [ "$waited" -eq 0 ] && echo "[$(date +%H:%M:%S)] gpu$gpu: busy (${free}MiB free, need ${need}MiB) -- waiting"
    sleep 60; waited=$((waited+60))
  done
  while :; do
    line=$(pop); [ -z "$line" ] && break
    dose=${line%% *}; pol=${line#* }
    [ -f "$OUT/$dose.json" ] && { echo "[$(date +%H:%M:%S)] gpu$gpu: $dose done"; continue; }
    echo "[$(date +%H:%M:%S)] gpu$gpu: $dose"
    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/probe_learnability.py "$pol" "$OUT/$dose.json" \
      --n "$N" --tp 1 --scorer gsm8k --source "$SRC" --val_dir "$VAL" \
      --max_tokens "$MAX_TOKENS" --max_prompt_tokens 512 --max_model_len "$MAX_MODEL_LEN" \
      --gpu_mem_util "$MEMUTIL" --logprobs_topk "$TOPK" --logprobs_store entropy \
      --save_text_per_prompt "$N" --chunk_prompts "$CHUNK" \
      > "$LOGS/$dose.log" 2>&1
    if [ -f "$OUT/$dose.json" ]; then echo "[$(date +%H:%M:%S)] gpu$gpu: $dose OK"
    else echo "[$(date +%H:%M:%S)] gpu$gpu: $dose FAILED -- $LOGS/$dose.log"; tail -4 "$LOGS/$dose.log"; fi
  done
}
for g in $GPUS; do lane "$g" & done
wait
rm -f "$QUEUE" "$LOCK"
echo "[$(date +%H:%M:%S)] ALL DOSES COMPLETE: $(ls "$OUT"/*.json 2>/dev/null | wc -l)/21"
