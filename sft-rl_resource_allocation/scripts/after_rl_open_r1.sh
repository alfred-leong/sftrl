#!/usr/bin/env bash
# One-off chain (2026-11-14): wait for the current run_full.sh (GRPO -> RL evals -> report) to finish,
# then re-run the pipeline, which now also plans/trains/evaluates SFT for open_r1_class@1.0
# (finished stages are skipped) and regenerates the report.
cd "$(dirname "$0")/.."
while kill -0 3483481 2>/dev/null; do sleep 60; done
if [ ! -f runs/qwen3-1.7b/rl/main/summary.json ]; then
    echo "$(date) first pipeline ended without RL summary; not starting open_r1_class SFT" ; exit 1
fi
echo "$(date) first pipeline done; starting second pass"
exec scripts/run_full.sh
