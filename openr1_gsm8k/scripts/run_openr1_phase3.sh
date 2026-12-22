#!/usr/bin/env bash
# Study E Phase 3: merge a QUINTILE spread of SFT checkpoints (every 20% of training
# tokens) into ChatML+EOS-synced standalone policies for the pass@100 probe and GRPO.
#
#   openr1-p00        = raw base, no adapter  -- ARM-INDEPENDENT, merged once and
#                       shared by every batch-size arm (RL-from-base is one run, not four)
#   openr1-<arm>-p20  = checkpoint nearest 20% of that arm's total training tokens
#   ...p40 / p60 / p80
#   openr1-<arm>-p100 = checkpoint-final
#
# Because the token_interval is frozen across arms (logs/openr1/frozen.md), pXX means
# the same number of training tokens in every arm -- that is what makes the arms
# comparable.
#
# Fast (~2 min/merge). Resumable: a policy whose config.json exists is skipped.
#   ARM=bs128 bash scripts/run_openr1_phase3.sh
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # repo root (was hardcoded to the training machine)
ROOT="${ROOT:-/external2/alfred/sft2rl-transition-signal}"   # data / checkpoint root; override with ROOT=...
BASE=/external2/alfred/models/Qwen3-4B-Base
PY_RL=/home/alfred/miniconda3/envs/sft2rl-rl/bin/python
ARM="${ARM:-bs128}"
SFTDIR="$ROOT/runs-openr1/$ARM"
MERGED="$ROOT/merged"
LOGDIR="$REPO/logs/openr1"; LOG="$LOGDIR/phase3-$ARM.log"; STATUS="$LOGDIR/STATUS-p3-$ARM"
mkdir -p "$LOGDIR"
export PYTHONPATH="$REPO/src" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
st(){ echo "$* @ $(date -u +%FT%TZ)" > "$STATUS"; }

[ -d "$SFTDIR/checkpoint-final" ] || { log "no $SFTDIR/checkpoint-final -> abort"; st "P3 ABORT"; exit 1; }

# Pick the checkpoint nearest each quintile mark. Emits "<label> <adapter|BASE>".
# Also records the ACTUAL token-% of each pick, so a later reader can see how far the
# nearest checkpoint sits from the nominal mark.
mapfile -t PLAN < <($PY_RL - "$SFTDIR" "$BASE" "$ARM" "$LOGDIR" <<'PY'
import sys, os, json
d, base, arm, logdir = sys.argv[1:5]
man = json.load(open(os.path.join(d, "manifest.json")))["checkpoints"]
total = json.load(open(os.path.join(d, "final_metrics.json")))["tokens_seen"]
picks = {"p00": {"src": base, "actual_pct": 0.0, "step": 0, "tokens": 0}}
print("p00", base)
for q in (20, 40, 60, 80):
    best = min(man, key=lambda c: abs(c["tokens_seen"] - q / 100.0 * total))
    pct = 100.0 * best["tokens_seen"] / total
    picks[f"p{q:02d}"] = {"src": best["checkpoint"], "actual_pct": round(pct, 2),
                          "step": best["step"], "tokens": best["tokens_seen"]}
    sys.stderr.write(f"p{q:02d} <- {best['checkpoint']} (actual {pct:.1f}%)\n")
    print(f"p{q:02d}", best["checkpoint"])
picks["p100"] = {"src": os.path.join(d, "checkpoint-final"), "actual_pct": 100.0,
                 "step": None, "tokens": total}
print("p100", os.path.join(d, "checkpoint-final"))
with open(os.path.join(logdir, f"dose_map-{arm}.json"), "w") as f:
    json.dump({"arm": arm, "total_tokens": total, "picks": picks}, f, indent=2)
PY
)

log "======== Study E Phase 3 (quintile merge, arm=$ARM) START ========"
st "P3 $ARM merging"
for line in "${PLAN[@]}"; do
  LABEL="${line%% *}"; SRC="${line#* }"
  # p00 is the raw base and identical for every arm -> unqualified name, merged once.
  if [ "$LABEL" = "p00" ]; then POL="$MERGED/openr1-p00"; else POL="$MERGED/openr1-$ARM-$LABEL"; fi
  [ -f "$POL/config.json" ] && { log "$LABEL exists ($POL) -> skip"; continue; }
  ADAPT=(); [ "$SRC" != "$BASE" ] && ADAPT=(--adapter "$SRC")
  log "$LABEL merge (src=$SRC -> $POL)"
  $PY_RL -m sft2rl.merge --base "$BASE" "${ADAPT[@]}" --out "$POL" \
      --chat_template chatml >> "$LOG" 2>&1 \
    && log "$LABEL DONE" || { log "$LABEL MERGE FAILED"; st "P3 FAIL $LABEL"; exit 1; }
done
log "======== Study E Phase 3 COMPLETE (arm=$ARM) ========"; st "P3 $ARM done"
