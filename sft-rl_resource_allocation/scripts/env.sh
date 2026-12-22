# Sourced by every launcher. Reuses the verl env built by ../openthoughts3_deepmath/setup.sh
# (verl acad9875 + its patches/verl.patch, torch 2.13.0+cu130, vLLM 0.29.0, transformers 5.12.1).
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SFT_RL=${SFT_RL:-$ROOT/../openthoughts3_deepmath}   # folder with setup.sh, local.env and envs/; override with SFT_RL=...
[ -f "$SFT_RL/local.env" ] && source "$SFT_RL/local.env"
if [ -n "${RAY_TMPDIR:-}" ]; then export RAY_TMPDIR; mkdir -p "$RAY_TMPDIR"; fi
# verl env: $PY, else $VERL_ENV, else ENV_ROOT from $SFT_RL/local.env (default $SFT_RL/envs)
PY=${PY:-${VERL_ENV:-${ENV_ROOT:-$SFT_RL/envs}/verl}/bin/python}
# python with matplotlib for src/plot.py (reports/plots only); falls back to $PY
PLOT_PY=${PLOT_PY:-$( [ -x /home/alfred/miniconda3/envs/jobs/bin/python ] && echo /home/alfred/miniconda3/envs/jobs/bin/python || echo "$PY")}
export PATH=$(dirname "$PY"):$PATH
export PYTHONPATH=$ROOT:${PYTHONPATH:-}
cd "$ROOT"
