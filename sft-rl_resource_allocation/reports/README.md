# Reports

**Start here: [overall_report.md](overall_report.md)**. It covers the question, setup, one table across every study, findings and caveats.

Per-study reports (generated; every checkpoint, spend breakdown, plots):

| Study | Report | Generator |
|:--|:--|:--|
| Qwen3-1.7B-Base, pure SFT vs pure RL | [qwen3-1.7b/results.md](qwen3-1.7b/results.md) | `src/plot.py` |
| Qwen3-4B-Base, pure SFT vs pure RL | [qwen3-4b/results.md](qwen3-4b/results.md) | `EXP=qwen3-4b src/plot.py` |
| Llama-3.2-3B, pure SFT vs pure RL | [llama-3.2-3b/results.md](llama-3.2-3b/results.md) | `EXP=llama-3.2-3b src/plot.py` |
| Qwen3-1.7B-Base, mixed SFT -> GRPO | [qwen3-1.7b-sft2rl/results.md](qwen3-1.7b-sft2rl/results.md) | `EXP=qwen3-1.7b-sft2rl src/plot_mix.py` |
| Llama-3.2-3B, mixed SFT -> GRPO (+ switch runs) | [llama-3.2-3b-sft2rl/results.md](llama-3.2-3b-sft2rl/results.md) | `EXP=llama-3.2-3b-sft2rl src/plot_mix.py` |
| RL-readiness backtest (both mixed studies) | [transition_analysis/backtest.md](transition_analysis/backtest.md) | `src/backtest_readiness.py` |

Dataset-level files:
- `dataset_stats.json`: token statistics and trace cost per price scenario.
- `decontamination.json`: the 9 training rows removed for benchmark overlap.

Validation mean@8 at $500 (100 held-out problems, temp 0.6):

| Base model | Base | Pure RL | Pure SFT $2/M (min val loss / last) | Pure SFT $12/M | Pure SFT $30/M | Best SFT -> GRPO mix |
|:--|--:|--:|--:|--:|--:|--:|
| Qwen3-1.7B-Base | 0.191 | **0.446** | 0.329 / 0.329 | 0.263 / 0.260 | 0.225 / 0.251 | 0.438 (50/50) |
| Llama-3.2-3B | 0.001 | 0.120 | 0.150 / 0.152 | 0.059 / 0.062 | 0.041 / 0.048 | **0.201** (75/25, GRPO from SFT epoch 2.5) |
| Qwen3-4B-Base | 0.371 | **0.679** | 0.610 / 0.616 | 0.554 / 0.596 | 0.509 / 0.554 | not run |
