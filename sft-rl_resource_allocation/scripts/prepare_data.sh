#!/usr/bin/env bash
# Stage 1: download (pinned revisions), decontaminate, split, dataset stats. CPU only, ~2 min.
set -euo pipefail
source "$(dirname "$0")/env.sh"
$PY -m src.download all
$PY -m src.data splits      # data/splits/{val,pool}.parquet, indices.json; reports/decontamination.json
$PY -m src.data stats       # reports/dataset_stats.json
$PY -m src.data tokenize   # data/splits/{val,pool}_sft_tok.parquet (SFT token cache)
