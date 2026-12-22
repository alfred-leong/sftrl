#!/usr/bin/env bash
# Stage + merge + verify every math-gsm dose. Resumable: a dose whose merged dir
# already carries a .verified stamp is skipped.
#
#   bash scripts/math_gsm/merge_all.sh          # all 20 checkpoints + p00
#   JOBS=6 bash scripts/math_gsm/merge_all.sh
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
# ARM selects which SFT arm to merge. The 0.6B tree stays where it already lives (in
# alfred's world-writable dir); the 1.7B tree goes under our own account. Its adapters put
# lm_head in modules_to_save rather than target_modules, so merge.py's untie path is
# reached by a different branch -- verify_merge.py is the gate that this actually worked.
ARM=${ARM:-gsm8k-qwen3-06b}
if [ "$ARM" = "gsm8k-qwen3-17b" ]; then
  DEFROOT=/home/daohieu/maplecg_nfs_public/daohieu/sft2rl-transition-signal/math-gsm-17b
else
  DEFROOT=/home/daohieu/maplecg_nfs_public/alfred/sft2rl-transition-signal/math-gsm
fi
ROOT=${DATA_ROOT:-$DEFROOT}
export ARM
# SEED selects the SFT run. seed1 keeps the original flat layout so nothing already on
# disk moves; seed2/seed3 live in their own subtree. p00 is the raw base model and is
# seed-independent, so it is merged once under seed1 and reused.
SEED=${SEED:-1}
if [ "$SEED" = "1" ]; then G=$ROOT; else G=$ROOT/seed$SEED; fi
HFSEED=seed$SEED
TOKDIR=$G/tokenizer            # each SFT seed ships its own tokenizer/ in the HF repo
export HFSEED TOKDIR
PY=/home/daohieu/maplecg_nfs/miniconda3/envs/qwen/bin/python
JOBS=${JOBS:-5}
CKS=${CKS:-"11 22 33 45 57 68 79 90 102 114 125 136 147 159 171 182 193 204 216 228"}
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$REPO/outputs/peftlib:$REPO/src"
mkdir -p "$G/merged" "$G/logs" "$TOKDIR"

# Stage this seed's tokenizer once; his merge.py reads the tokenizer from the adapter dir,
# and the uploaded checkpoint dirs carry only the two adapter files.
if [ ! -f "$TOKDIR/tokenizer.json" ]; then
  HFSEED=$HFSEED $PY - "$TOKDIR" <<'EOF'
import os, sys, pathlib, shutil
from huggingface_hub import snapshot_download
T=pathlib.Path(sys.argv[1]); seed=os.environ["HFSEED"]
R=f"merged/gsm8k-qwen3-06b/{seed}/tokenizer"
p=snapshot_download("sft2rl/math-gsm", local_dir=str(T.parent/"hf"), allow_patterns=[R+"/*"])
for f in (pathlib.Path(p)/R).iterdir(): shutil.copy2(f, T/f.name)
print(f"tokenizer staged for {seed}")
EOF
fi

stage() {  # download one adapter + drop the SFT tokenizer beside it (his merge.py reads it there)
  local ck=$1 d="$G/adapters/ck$ck"
  [ -f "$d/adapter_model.safetensors" ] && return 0
  $PY - "$G" "$ck" <<'EOF'
import os, sys, shutil, pathlib
from huggingface_hub import snapshot_download
G, ck = pathlib.Path(sys.argv[1]), sys.argv[2]
R = f"merged/{os.environ['ARM']}/{os.environ['HFSEED']}/adapters/checkpoint-{ck}"
p = snapshot_download("sft2rl/math-gsm", local_dir=str(G/"hf"), allow_patterns=[R+"/*"])
src, dst = pathlib.Path(p)/R, G/f"adapters/ck{ck}"; dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir(): shutil.copy2(f, dst/f.name)
TOK = pathlib.Path(os.environ["TOKDIR"])
for f in ("tokenizer.json","tokenizer_config.json","chat_template.jinja"):
    shutil.copy2(TOK/f, dst/f)
EOF
}

one() {
  local ck=$1 log="$G/logs/ck$ck.log"
  [ -f "$G/merged/ck$ck/.verified" ] && { echo "[skip] ck$ck"; return 0; }
  { stage "$ck" \
    && $PY -m sft2rl.merge --base "$ROOT/base-model" --adapter "$G/adapters/ck$ck" \
         --out "$G/merged/ck$ck" --chat_template chatml \
    && $PY scripts/math_gsm/verify_merge.py --base "$ROOT/base-model" \
         --adapter "$G/adapters/ck$ck" --merged "$G/merged/ck$ck"; } >"$log" 2>&1
  if grep -q "^RESULT: PASS" "$log"; then touch "$G/merged/ck$ck/.verified"; echo "[ok]   ck$ck"
  else echo "[FAIL] ck$ck -- see $log"; fi
}

# p00: base re-saved with the identical tokenizer/EOS setup, no adapter to verify against.
# Seed-independent -- merged once under seed1, not duplicated per seed.
if [ "$SEED" = "1" ] && [ ! -f "$G/merged/p00/.verified" ]; then
  $PY -m sft2rl.merge --base "$ROOT/base-model" --out "$G/merged/p00" \
      --chat_template chatml >"$G/logs/p00.log" 2>&1 \
    && touch "$G/merged/p00/.verified" && echo "[ok]   p00" || echo "[FAIL] p00"
fi

n=0
for ck in $CKS; do
  one "$ck" & n=$((n+1))
  [ $((n % JOBS)) -eq 0 ] && wait
done
wait
echo "=== done: $(ls -d $G/merged/*/.verified 2>/dev/null | wc -l) verified ==="
