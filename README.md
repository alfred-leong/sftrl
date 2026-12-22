# SFT + RL: when to stop supervised fine-tuning and start reinforcement learning

Code, configurations and result files for a set of experiments on post-training a base language
model with supervised fine-tuning (SFT) followed by reinforcement learning (RL, GRPO). The
experiments ask two questions:

1. **When should SFT stop and RL start?** Is there a signal, measured on an SFT checkpoint, that
   predicts how good the model will be after RL from that checkpoint?
2. **Given a fixed budget ($500), how should it be split between buying SFT traces and RL compute?**

Each folder is one experiment family, with its own README, environment and results:

| Folder | Experiments | Stack | Models |
|---|---|---|---|
| [`openr1_gsm8k/`](openr1_gsm8k/) | OpenR1-Math study, GSM8K study | PEFT LoRA SFT, trl `GRPOTrainer` + vLLM, lm-eval | Qwen3-0.6B / 1.7B / 4B-Base |
| [`aesl_reproduction/`](aesl_reproduction/) | Signal check on the checkpoints of the AESL reproduction (results) | probes of `openr1_gsm8k/` | Qwen2.5-7B-Instruct, Qwen3-4B-Base |
| [`openthoughts3_deepmath/`](openthoughts3_deepmath/) | OpenThoughts3 → DeepMath study | verl (full fine-tuning SFT, LoRA GRPO), vLLM, evalchemy | Qwen3-4B-Base |
| [`sft-rl_resource_allocation/`](sft-rl_resource_allocation/) | Fixed-budget study | verl + vLLM with a dollar ledger; uses the environment of `openthoughts3_deepmath/` | Qwen3-1.7B-Base, Qwen3-4B-Base, Llama-3.2-3B |

`sft-rl_resource_allocation/scripts/env.sh` looks for `../openthoughts3_deepmath`; set `SFT_RL=/path`
if you move it.

## Experiments

### Signals for the SFT → RL transition

| Experiment | Setup | Folder | Run it | Results and figure scripts |
|---|---|---|---|---|
| **OpenR1-Math study** | Qwen3-4B-Base; LoRA SFT on OpenR1-Math-46k; GRPO on DAPO-Math-17k from six SFT checkpoints; MATH-500, Minerva, AIME 2024/2025, AMC 2023 | `openr1_gsm8k` | `scripts/run_openr1_pipeline.sh` (phases: `run_openr1_sft.sh`, `_phase3.sh`, `_passk.sh`, `_ceiling_bisect.sh`, `_phase4.sh`, `_phase5.sh`) | `results_updated/full_post_sft_metrics.csv`; `results_updated/plot_openr1.py` |
| **GSM8K study** | Qwen3-0.6B / 1.7B / 4B-Base; LoRA SFT on GSM8K, 20 checkpoints per run, 3 seeds; GRPO on Tulu 3 Personas Math Grade from every checkpoint; GSM8K, SVAMP, MultiArith | `openr1_gsm8k` | evaluation: `eval_gsm/`; signal probes: `scripts/math_gsm/` | `data/math_gsm*_meta/`, `results_updated*/`, `logs/math_gsm_*findings.md`, `logs/math_gsm_sft_qualitative_analysis.md` |
| **AESL reproduction** | Qwen2.5-7B-Instruct and Qwen3-4B-Base; full fine-tuning SFT on 3k OpenR1 examples, checkpoints at steps 100 / 200 / 300 / 468; 120 GRPO steps | `aesl_reproduction` | SFT and GRPO training: the AESL repository, [github.com/LXXXXR/AESL](https://github.com/LXXXXR/AESL) | `signals.csv`, `picks.csv` and figures per model; `README.md`, `findings.md` |
| **OpenThoughts3 → DeepMath study** | Qwen3-4B-Base; full fine-tuning SFT on 400k rows of OpenThoughts3; LoRA GRPO with DAPO dynamic sampling on DeepMath-103K (difficulty ≥ 7); AIME24/25, AMC23, MATH500, GPQA-Diamond, LiveCodeBench | `openthoughts3_deepmath` | `scripts/sft.sh`, `scripts/grpo_deepmath_dapo.sh`, `scripts/eval.sh`, `scripts/readiness_probe.py` | `eval_results_summary/`, `probes/readiness/`; `scripts/plot_sft_vs_rl.py`, `scripts/plot_readiness.py` |

The signals studied are pass@k, signal@k (`grad_available` in the code: the share of prompts whose
group of k rollouts is neither all correct nor all wrong, so GRPO gets a gradient), reward
standard deviation, confidence (1 / perplexity), token entropy, log-det and UMPIRE over sample
embeddings, and Self-BLEU. Definitions: `openr1_gsm8k/src/sft2rl/passk_math.py`,
`uncertainty.py` and `UNCERTAINTY.md`.

### Post-training under a fixed budget

All in `sft-rl_resource_allocation`, on `Elliott/Openr1-Math-46k-8192` with a $500 budget covering
purchased traces and training GPU time.

| Experiment | Run it | Results and figure scripts |
|---|---|---|
| **Pure SFT vs pure RL**, three base models | `scripts/run_full.sh` | `reports/overall_report.md`; `src/plot_pure_bars.py` |
| **Budget splits**: 25/75, 50/50, 75/25 SFT → GRPO | `scripts/run_mix.sh` | `reports/<EXP>-sft2rl/`; `src/plot_alloc_bars.py` |
| **When to switch**: GRPO from different SFT epochs of one run; RL-readiness metrics | `scripts/run_switch_grpo.sh`, `scripts/run_transition_analysis.sh` | `reports/transition_analysis/`; `src/plot_switch_signals.py`, `src/backtest_readiness.py` |

Each folder's README gives the exact commands, hyperparameters and file layout.

## What is not in this repository

- **AESL training code.** For the full fine-tuning SFT and the GRPO runs of the AESL reproduction,
  refer to <https://github.com/LXXXXR/AESL>. This repository holds the results of the signal check
  on those checkpoints (`aesl_reproduction/`), not the scripts that computed them.
- **Model weights, datasets, raw generations and training logs.** Datasets and base models are
  downloaded at pinned revisions by each folder's scripts.

## Reproducing

All training and sampling needs GPUs; the original runs used 4–8 NVIDIA H200s. Follow the README of
the folder for the experiment you want:

```bash
# OpenThoughts3 → DeepMath study and the fixed-budget study share one environment
cd openthoughts3_deepmath && ./setup.sh                       # clones and patches verl, evalchemy; builds envs/
cd ../sft-rl_resource_allocation && scripts/prepare_data.sh && scripts/run_full.sh

# OpenR1-Math and GSM8K studies
cd openr1_gsm8k && bash scripts/setup_env.sh && pip install -e .
```

Paths in `openr1_gsm8k` configs point at the original training machine
(`/external2/alfred/...`); its README lists what to change. `openthoughts3_deepmath` reads machine paths from
`local.env` (template: `local.env.example`).

### Checks that run without a GPU

```bash
# fixed-budget study: ledger, reward and split tests (19 pass; 6 need the prepared data splits)
cd sft-rl_resource_allocation && python -m pytest -q tests/

# fixed-budget study: figures and tables from the committed result files
python -m src.plot_pure_bars && python -m src.plot_alloc_bars && python -m src.plot_switch_signals
python src/backtest_readiness.py && python src/overall_report.py

# OpenThoughts3 → DeepMath study: figures from the committed evaluation summaries and probe metrics
cd ../openthoughts3_deepmath
uv run scripts/plot_sft_vs_rl.py Qwen3-4B-Base --stage grpo_deepmath_dapo
uv run scripts/plot_readiness.py

# OpenR1-Math study figures; GSM8K study seed spread of post-RL accuracy; unit tests
cd ../openr1_gsm8k
(cd results_updated && python plot_openr1.py)
python scripts/math_gsm/seed_variance.py
PYTHONPATH=src python tests/test_uncertainty.py
PYTHONPATH=src python -m pytest -q tests/test_passk.py tests/test_rewards.py tests/test_ifeval_rlvr.py
```

The plotting commands need matplotlib, numpy, pandas and pyyaml; the last two lines need
scikit-learn, langdetect, nltk and math-verify.
