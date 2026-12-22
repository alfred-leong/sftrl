#!/usr/bin/env bash
# Build the three conda envs this project needs, from the lockfiles in envs/.
#
#   sft2rl-rl    <- envs/rl.lock.txt    GRPO + probe_learnability.py   (trl 1.7.0)
#   sft2rl-eval  <- envs/eval.lock.txt  lm-eval harness                (lm_eval 0.4.12, trl 1.6.0)
#   sft2rl       <- clone of sft2rl-eval, which already carries the exact SFT pin set
#                   (trl 1.6.0 / transformers 5.12.1 / peft 0.19.1 / accelerate 1.14.0)
#
# The trl 1.6 vs 1.7 split is DELIBERATE: GRPO colocate needs 1.7, so sft2rl-rl stays a
# separate env. The env NAMES are load-bearing -- run_openr1_phase3.sh and
# run_openr1_passk.sh hardcode /home/alfred/miniconda3/envs/sft2rl-rl/bin/python.
#
#   bash scripts/setup_env.sh              # all three
#   ONLY=sft2rl-rl bash scripts/setup_env.sh
#
# This replaces the old `conda create --clone fedctx` path, which only worked on the
# original box: fedctx was a hand-built torch 2.11/cu130 env that exists nowhere else.
# The lockfiles are exact `pip freeze` captures of the envs that produced Studies B-E.
#
# torch 2.11 pulls its own cuda-toolkit==13.0.2 through pip, so no system CUDA 13 is
# needed. Do NOT chase causal-conv1d: it fails to build against system nvcc 12.9 (see
# ccv1d_build*.log under ROOT) and is in neither lockfile.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYVER="${PYVER:-3.12}"
ONLY="${ONLY:-}"
source "$(conda info --base)/etc/profile.d/conda.sh"

have_env(){ conda env list | awk '{print $1}' | grep -qx "$1"; }
want(){ [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

build(){
  local name="$1" lock="$2" rc
  want "$name" || return 0
  echo "=== $name  <-  $lock"
  if have_env "$name"; then
    echo "    exists; installing into it (pip is idempotent on pinned requirements)"
  else
    conda create -y -n "$name" "python=$PYVER" || { echo "FAILED to create $name" >&2; return 1; }
  fi
  conda activate "$name" || return 1
  # Do NOT `pip install --upgrade pip` here. conda still owns its own pip record, so a
  # pip-upgraded env that is later `conda create --clone`d ends up with TWO pip
  # dist-info dirs over one mixed package tree, and pip in the clone dies with
  # "cannot import name 'get_runnable_pip'". The stock pip installs these locks fine.
  # --no-deps is REQUIRED, not an optimisation. The lockfiles are complete `pip freeze`
  # closures, so there is nothing left to resolve -- and asking pip to resolve them fails
  # outright: cuda-tile[tileiras]==1.3.0 declares nvidia-cuda-nvcc>=13.2,<13.3 while the
  # freeze pins nvidia-cuda-nvcc==13.0.88 next to nvidia-cuda-tileiras==13.2.78. Those
  # coexist happily once installed (they did on the old box); they just cannot be
  # re-derived by the resolver. --no-deps installs the recorded set verbatim.
  python -m pip install --no-input --no-deps -r "$REPO/$lock"
  rc=$?
  conda deactivate
  [ "$rc" -eq 0 ] || { echo "FAILED: pip exited $rc for $name" >&2; return 1; }
}

build sft2rl-rl   envs/rl.lock.txt   || exit 1
build sft2rl-eval envs/eval.lock.txt || exit 1

if want sft2rl; then
  echo "=== sft2rl  <-  clone of sft2rl-eval"
  if have_env sft2rl; then
    echo "    exists; skipping clone"
  elif have_env sft2rl-eval; then
    conda create -y --clone sft2rl-eval --name sft2rl || exit 1
  else
    echo "FAILED: sft2rl-eval must exist before sft2rl can be cloned from it" >&2; exit 1
  fi
  # bitsandbytes is the ONE thing eval.lock.txt cannot supply: the eval env never
  # trains, so it never needed it, and there is no sft.lock.txt. Every SFT config in
  # this repo (Studies B/C/D and openr1) sets `optim: adamw_8bit`, which is the paper
  # setting -- install the library rather than changing the optimizer, or the SFT runs
  # stop being comparable to the prior studies.
  conda activate sft2rl || exit 1
  python -c "import bitsandbytes" 2>/dev/null \
    || python -m pip install --no-input --no-deps bitsandbytes
  conda deactivate
fi

echo
echo "=== verification"
for e in sft2rl sft2rl-rl sft2rl-eval; do
  want "$e" || continue
  p="$(conda info --base)/envs/$e/bin/python"
  echo "--- $e"
  [ -x "$p" ] || { echo "    MISSING"; continue; }
  "$p" - <<'PY'
import importlib
for m in ["torch","transformers","trl","peft","accelerate","datasets","vllm","lm_eval","math_verify"]:
    try:
        mod = importlib.import_module(m)
        print(f"    {m:14s} {getattr(mod,'__version__','?')}")
    except Exception as ex:
        print(f"    {m:14s} -- {type(ex).__name__}")
import torch
print("    cuda:", torch.cuda.is_available(), torch.cuda.device_count(), "devices")
PY
done
echo
echo "Expect torch 2.11.0 everywhere; trl 1.7.0 in sft2rl-rl and 1.6.0 in sft2rl/sft2rl-eval."
