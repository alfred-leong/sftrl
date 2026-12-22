# openr1_gsm8k: LoRA SFT → GRPO pipeline and post-SFT signal probes

Is there a signal, measured on an SFT checkpoint, that predicts how good the model will be after
RL from that checkpoint? This folder holds two studies of that question:

| Study | What this folder holds |
|---|---|
| **OpenR1-Math study** ("Study E" in the code and logs): Qwen3-4B-Base, OpenR1-Math SFT → DAPO-Math GRPO | SFT, merge, pass@k probe, GRPO, held-out evaluation, analysis and plots |
| **GSM8K study**: Qwen3-0.6B / 1.7B / 4B-Base, GSM8K SFT → Tulu 3 Personas Math Grade GRPO | The checkpoint evaluator, the signal-probe pipeline, all per-checkpoint metrics and the result figures |

The same probes were applied to the checkpoints of the AESL reproduction; those results are in
[`../aesl_reproduction/`](../aesl_reproduction/).

The candidate signals (pass@k, signal@k (`grad_available` in the code), reward std, confidence, token entropy, log-det, UMPIRE,
Self-BLEU) are computed by `scripts/probe_learnability.py`, `scripts/embed_completions.py` and
`src/sft2rl/uncertainty.py`.

The package is `sft2rl` (`src/sft2rl/`): LoRA SFT with token-interval checkpoints, adapter
merging, GRPO on trl's `GRPOTrainer` with vLLM rollouts, verifiable rewards, and the
uncertainty / diversity metrics.

## Layout

```
src/sft2rl/
  config.py modeling.py trainer.py callbacks.py train.py   LoRA SFT (completion-only loss, checkpoints every N training tokens, val loss per source)
  merge.py                 adapter (or raw base) -> standalone ChatML policy for vLLM / GRPO / lm-eval
  data/                    split.py, tokenize.py (SFT corpora), paper_datasets.py (GSM8K / IFEval sets of Kang et al.)
  rl/train_grpo.py         GRPO (trl GRPOTrainer, vLLM colocate), rl/data.py (RL prompt sets), rl/config.py
  rl/rewards/              math_reward.py (math-verify on \boxed{}), GSM8K exact match, IFEval verifier
  passk_math.py            exact pass@k, signal@k (grad_available), reward std@k from n samples
  uncertainty.py           token / predictive / quadratic entropy, log-det, UMPIRE (see UNCERTAINTY.md)
  eval_checkpoint.py       validation loss of one checkpoint
scripts/
  run_openr1_*.sh          the OpenR1-Math study, phase by phase (below)
  probe_learnability.py    sample n completions per prompt with vLLM and score them: pass@k, signal@k,
                           reward std, first-generation NLL (confidence = 1/ppl), per-token entropy
  embed_completions.py     embeddings of the sampled completions (for log-det / UMPIRE)
  analyze_openr1_passk.py, analyze_gated_signal.py, analyze_openr1_bench.py,
  collect_openr1_results.py, make_study_e_matrix.py, rescore_openr1_avg8.py   analysis of the OpenR1-Math study
  check_contamination.py, verify_decontam.py, build_passk_probe_set.py        data checks and the frozen probe set
  run_sft.sh, run_grpo.sh, run_lm_eval.sh, prepare_data.sh, setup_env.sh      generic launchers and env build
  math_gsm/                GSM8K study probe pipeline (below)
configs/
  sft/openr1/, rl/openr1/  the OpenR1-Math study (bs128head is the main arm)
  rl/qwen3base/base.yaml   GRPO base config that rl/openr1/base.yaml inherits from
  lm_eval/tasks/           held-out benchmark task definitions (MATH-500, Minerva, AIME24/25, AMC23)
  accelerate/              multi-GPU launch configs
  (other folders)          earlier exploratory studies; kept because configs inherit from one another
envs/                      pip freeze of the two conda envs (rl, eval); scripts/setup_env.sh builds them
tests/                     reward, pass@k, uncertainty and SFT-format tests
eval_gsm/                  GSM8K study evaluator: GSM8K / SVAMP / MultiArith (300 problems each) with its own README
data/math_gsm_meta/, data/math_gsm17b_meta/   GSM8K study per-checkpoint metrics, 3 seeds (0.6B, 1.7B)
results_updated/           OpenR1-Math study figures and matrix; GSM8K study (0.6B) figures and CSVs
results_updated_17b/, results_updated_4b/     GSM8K study figures for the 1.7B and 4B models
run_records/openr1-bs128head/   the OpenR1-Math SFT run's resolved config, checkpoint manifest, val loss,
                           and the pass@k probe summaries of the six checkpoints
logs/                      write-ups: FINDINGS.md (all studies), openr1/ (OpenR1-Math study design and frozen
                           values), math_gsm_*findings.md, HANDOVER.md, math_gsm_sft_qualitative_analysis.md
```

## Environment

```bash
bash scripts/setup_env.sh        # builds conda envs sft2rl-rl, sft2rl-eval, sft2rl from envs/*.lock.txt
pip install -e .                 # or run with PYTHONPATH=src
```

Stack of the original runs: torch 2.11 (cu130), transformers 5.12, peft 0.19.1, trl 1.6 (SFT,
eval) and 1.7 (GRPO), vLLM, lm-eval 0.4.12, math-verify 0.9.0. The GSM8K probes used a
separate env with vLLM 0.22.1 (`logs/HANDOVER.md`, section 2).

**Paths to adapt.** The runs used machine-specific locations:

- `ROOT` in `scripts/run_openr1_*.sh` (default `/external2/alfred/sft2rl-transition-signal`): data,
  checkpoints, merged models, evaluation output. Override with `ROOT=/your/path`.
- In the YAML configs: `model.path`, `data.*_dir`, `output.root`.
- `scripts/run_openr1_phase3.sh` and `run_openr1_passk.sh` call the `sft2rl-rl` env by its conda path.
- GSM8K study: `SFT2RL_DATA_06B` / `SFT2RL_DATA_17B` (or `SFT2RL_DATA`) and `PY` for `scripts/math_gsm/`.

`REPO` in the `run_openr1_*.sh` launchers defaults to this folder.

## OpenR1-Math study

Qwen3-4B-Base, LoRA rank 32 on all projections plus a trained `lm_head`, SFT on
`Elliott/Openr1-Math-46k-8192` (45,391 examples, 385M tokens over 2 epochs, max length 8,192,
batch 128, lr 5e-5). Checkpoints at 18 / 41 / 59 / 82 / 100% of the SFT tokens (`p20` … `p100`)
and the untrained base (`p00`). GRPO from each on `open-r1/DAPO-Math-17k-Processed`: 250 steps of
8 prompts × 8 generations (2,000 prompts), math-verify reward.

| Step | Command | Config |
|---|---|---|
| SFT | `ARM=bs128head GPUS=0,1,2,3 bash scripts/run_openr1_sft.sh` | `configs/sft/openr1/bs128head.yaml` |
| Merge the six starting points | `ARM=bs128head bash scripts/run_openr1_phase3.sh` | |
| pass@k probe, 100 DAPO prompts × 100 samples | `ARM=bs128head GPUS=0 bash scripts/run_openr1_passk.sh` (several GPUs: `run_openr1_probe_chain.sh`) | `logs/openr1/passk_prompts.json` |
| Largest rollout batch that fits | `GPUS=0,1 bash scripts/run_openr1_ceiling_bisect.sh` | `logs/openr1/ceiling_bisect.md` |
| GRPO from the six starting points | `ARM=bs128head GPUS=0,1 COMPLETIONS=64 bash scripts/run_openr1_phase4.sh` | `configs/rl/openr1/sweep/bs128head-p*-s1.yaml` |
| Held-out benchmarks | `ARM=bs128head GPUS=0 bash scripts/run_openr1_phase5.sh` | `configs/lm_eval/tasks/openr1_*.yaml` |
| All of the above | `scripts/run_openr1_pipeline.sh` | |
| Signal table with Spearman ρ against the post-RL weighted mean | `python scripts/make_study_e_matrix.py` | writes `results_updated/full_post_sft_metrics.csv` |
| Figures | `cd results_updated && python plot_openr1.py` | |

Evaluation: MATH-500 and Minerva greedy; AIME 2024, AIME 2025 and AMC 2023 as the mean of 8
samples at temperature 0.6. The reported mean is weighted by problem count.

Main figures: post-RL accuracy per SFT checkpoint (`results_updated/e_plot1_benchmarks.png`),
validation loss against it (`e_plot2_valloss.png`), and confidence, 1/perplexity, against it
(`e_plot7_invppl.png`). The Spearman correlation of each signal with post-RL accuracy is the
`rho_vs_bench` column of `results_updated/full_post_sft_metrics.csv`: confidence ρ = 0.83, pass@k
ρ = 0.81–0.83 for k ≤ 4 and ≤ 0.32 for k ≥ 16, validation loss ρ = 0.60. `plot_openr1.py` runs
without a GPU (the measured values are in the script).

`run_records/openr1-bs128head/` holds the SFT run's `resolved_config.json`, `manifest.json`
(checkpoint → tokens seen), `val_metrics.jsonl`, and the probe summaries per checkpoint.
Design notes, corpus statistics and the values frozen for the study: `logs/openr1/`.

## GSM8K study

SFT of Qwen3-0.6B / 1.7B / 4B-Base on GSM8K with LoRA (4 epochs, 228 steps, a checkpoint every
0.2 epochs, 3 seeds), then 1,000 GRPO steps from every checkpoint. The adapters and metrics are
published in the Hugging Face repository `sft2rl/math-gsm`.

| What | Where |
|---|---|
| Evaluation of a merged checkpoint on GSM8K, SVAMP, MultiArith | `eval_gsm/` (`eval_sft_lm_eval.sh` reproduces the published numbers; see its README) |
| Per-checkpoint SFT accuracy, post-RL accuracy, train and validation loss, 3 seeds | `data/math_gsm_meta/` (0.6B), `data/math_gsm17b_meta/` (1.7B) |
| Merge the adapters and verify each merge | `scripts/math_gsm/merge_all.sh`, `verify_merge.py` |
| Sample 64 prompts × 64 completions per checkpoint | `scripts/math_gsm/run_probe_all.sh` (calls `scripts/probe_learnability.py`) |
| Embeddings, k-resolved metrics, UMPIRE alpha | `run_embed_all.sh`, `run_curves.py`, `fit_alpha.py` |
| Correlation with post-RL accuracy, figures, tables | `targets.py`, `phase0.py`, `transfer.py`, `seed_variance.py`, `make_matrix.py`, `plots.py` |
| Findings | `logs/math_gsm_findings.md`, `logs/math_gsm_17b_findings.md`, `logs/HANDOVER.md` |
| Qualitative reading of samples (three phases of SFT outputs) | `logs/math_gsm_sft_qualitative_analysis.md` |
| SFT and post-RL accuracy with validation loss, 4B model | `results_updated_4b/math_gsm_sft_rl_valloss_4b_dashed.png` |

`GSM_ARM=06b|17b` selects the model; `python scripts/math_gsm/config.py` prints every resolved
path. The data root (merged models, generations, curves) is set with `SFT2RL_DATA_06B` /
`SFT2RL_DATA_17B`. `python scripts/math_gsm/seed_variance.py` runs from the bundled metric files
alone (no GPU): it prints the seed-to-seed spread of post-SFT and post-RL accuracy per checkpoint.

## Not included

Model weights, raw generations, logprobs and embeddings (hundreds of GB).

## Tests

```bash
PYTHONPATH=src python tests/test_uncertainty.py
PYTHONPATH=src python -m pytest tests/test_passk.py tests/test_rewards.py tests/test_ifeval_rlvr.py
```

These need scikit-learn, langdetect, nltk and math-verify (46 checks pass with them installed).
`tests/test_openr1_sft_format.py` also needs the base model's tokenizer at the path in the configs.
