# sft-rl_resource_allocation: splitting a fixed $ budget between SFT traces and RL

With **$500** to improve a small base model at math reasoning, how should the money be split?
- **SFT:** buy reasoning traces from a teacher and fine-tune on them.
- **GRPO:** spend it on GPU time for RL.

The study uses three base models: `Qwen/Qwen3-1.7B-Base`, `Qwen/Qwen3-4B-Base` and `meta-llama/Llama-3.2-3B`.
- **Data:** `Elliott/Openr1-Math-46k-8192` (math problems with DeepSeek-R1 traces).
- **Hardware:** 8× H200.
- **Libraries:** verl (GRPO) and vLLM.
- **Cost accounting:** all prices and the budget are in `configs/cost.yaml`; the dollar ledger is `src/cost_ledger.py`.

**Results: [`reports/overall_report.md`](reports/overall_report.md)** has the setup, one table covering every study, findings and caveats.
Per-study reports are indexed in [`reports/README.md`](reports/README.md).

Validation mean@8 at $500 (100 held-out problems, temperature 0.6):

| Base model | Base | Pure RL | Pure SFT ($2/M traces) | Best SFT → GRPO mix |
|:--|--:|--:|--:|--:|
| Qwen3-1.7B-Base | 0.191 | **0.446** | 0.329 | 0.438 (50/50) |
| Llama-3.2-3B | 0.001 | 0.120 | 0.150 | **0.201** (75/25, GRPO from SFT epoch 2.5) |
| Qwen3-4B-Base | 0.371 | **0.679** | 0.610 | not run |

## Experiments and how to reproduce them

This folder expects the `openthoughts3_deepmath/` folder next to it (`scripts/env.sh` uses its verl
environment; set `SFT_RL=/path` if it is elsewhere).

| Experiment | Run it | Figures and tables |
|:--|:--|:--|
| Pure SFT vs pure RL at $500, three base models | `scripts/run_full.sh`, `EXP=qwen3-4b scripts/run_full.sh`, `EXP=llama-3.2-3b scripts/run_full.sh` | `python -m src.plot_pure_bars` → `reports/pure_sft_vs_rl.png` |
| 25/75, 50/50, 75/25 SFT → GRPO splits (Llama-3.2-3B, Qwen3-1.7B-Base) | `EXP=llama-3.2-3b-sft2rl scripts/run_mix.sh`, `EXP=qwen3-1.7b-sft2rl scripts/run_mix.sh` | `python -m src.plot_alloc_bars` → `reports/<EXP>/alloc_bars.png` |
| When to switch: GRPO from SFT epochs 1.5 / 2 / 2.5 of the Llama 75/25 run; RL-readiness metrics | `scripts/run_switch_grpo.sh`, `scripts/run_transition_analysis.sh` (`src/readiness.py`) | `python -m src.plot_switch_signals`, `python src/backtest_readiness.py` → `reports/transition_analysis/` |
| All numbers in one place | | `reports/overall_report.md`, `eval_results/<EXP>/<tag>/summary.json` |

The four commands in the last column run without a GPU from the files in this repository (they need
matplotlib, numpy, pandas and pyyaml). `src/plot_mix.py` and `src/plot_base_predictors.py`
additionally read model configs and per-sample generations that are kept on NFS only.

`configs/exp/qwen3-4b-sft2rl/` and its runs are a partly finished mixed study on Qwen3-4B-Base.

## Quick start for collaborators

Everything below is on NFS and readable by everyone. You don't need to rerun anything to analyse results.

| What | Where |
|:--|:--|
| This repository (code, configs, results, run metadata) | `/nfs_public/alfred/sft2rl-transition-signal/sft-rl_resource_allocation` (and GitHub) |
| **Model weights**: every evaluated checkpoint plus the base models, in Hugging Face format | `/nfs_public/alfred/sft2rl-transition-signal/resource_allocation_models/` (see its `README.md` and `MANIFEST.tsv`) |
| Data splits, GRPO prompt files, pinned raw downloads | the same folder, under `data/`; or `data/` in this repository on NFS |
| Per-sample generations (not in git, about 11 GB) | `eval_results/<EXP>/<tag>/samples_<set>.jsonl` in the NFS copy of this repository |

Find a checkpoint and its scores:

```bash
M=/nfs_public/alfred/sft2rl-transition-signal/resource_allocation_models
column -t -s$'\t' $M/MANIFEST.tsv | less -S         # exp, run, label, $ spent, scores, path
```

Load all final scores in Python (only needs pandas):

```python
import json, glob, pandas as pd
rows = []
for f in glob.glob("eval_results/*/*/summary.json"):                       # temp 0.6 evaluations
    exp, tag = f.split("/")[1:3]
    s = json.load(open(f))["sets"]
    rows.append({"exp": exp, "tag": tag, **{f"{k}_{m}": v[m] for k, v in s.items() for m in v if "@" in m}})
df = pd.DataFrame(rows)
```

- Spend and training position for each tag: `runs/<EXP>/{sft,rl}/<run>/eval_index.json` (`tag`, `cum_usd`, `step`, `epoch`, `path`).
- Each line of `samples_<set>.jsonl` holds one problem: `id`, `answer`, and lists over samples of `responses`, `extracted`, `correct`, `lengths` and `finish` (`length` = hit the token cap).
- Regenerate the reports and plots: `EXP=<exp> python src/plot_mix.py` (mixed studies), `EXP=<exp> python src/plot.py` (pure studies), `python src/overall_report.py --write`, `python src/backtest_readiness.py`. These need matplotlib, pyyaml, pandas and numpy, but no GPU.

## Repository layout

| Path | Contents |
|:--|:--|
| `configs/*.yaml` | base settings: `data.yaml` (splits), `sft.yaml`, `rl.yaml`, `eval.yaml`, `cost.yaml` (all prices + budget) |
| `configs/exp/<EXP>/` | per-experiment overlays, deep-merged onto `configs/*.yaml` when `EXP=<EXP>` is set |
| `src/` | code: `data.py` (splits, formatting), `download.py`, `sft_train.py`, `sft_plan.py`, `rl_train.py` + `rl_budget.py` (verl GRPO with the $ ledger), `reward.py`/`grader.py`, `evaluate.py`, `eval_runs.py`, `readiness.py`, reports (`plot.py`, `plot_mix.py`, `overall_report.py`, `backtest_readiness.py`), `publish_models.py` |
| `scripts/` | launchers (below); `env.sh` is sourced by all of them |
| `runs/<EXP>/{sft,rl}/<run>/` | run metadata (tracked): `summary.json`, `run_config.json`/`overrides.txt`, `cost.jsonl` (ledger; SFT losses), `verl_metrics_*.jsonl` (GRPO metrics per step), `eval_index.json`. SFT weights (`best/`, `final/`, `epoch_*/`) live here on NFS only. |
| `checkpoints/<EXP>/rl/<run>/` | GRPO checkpoints (NFS only; `global_step_*/actor/huggingface` = HF weights) |
| `eval_results/<EXP>/<tag>/` | `summary.json` (tracked) + `samples_<set>.jsonl` (NFS only); `temp1.0/`, `temp1.0_bench/` = evaluations at temp 1.0; `readiness/` = readiness features |
| `reports/` | generated reports and plots |
| `logs/` | raw logs (NFS only) |

**Experiments (`EXP`):**
- Unset or `qwen3-1.7b`, plus `qwen3-4b` and `llama-3.2-3b`: pure SFT vs pure RL.
- `qwen3-1.7b-sft2rl` and `llama-3.2-3b-sft2rl`: mixed SFT → GRPO.

## Data

**Source.** `Elliott/Openr1-Math-46k-8192` at pinned revision `bd025079`: 45,792 math problems, each with a DeepSeek-R1 trace (`target`, at most 8,192 tokens) and a ground-truth answer.

**Preparation** (`scripts/prepare_data.sh` → `src/download.py`, `src/data.py`; CPU only, about 2 minutes; fully deterministic):

1. **Download** the dataset and the four benchmarks at pinned revisions (table below) into `data/raw/`.
2. **Decontaminate.** A training row is dropped if its problem matches a benchmark problem exactly after normalisation, or contains at least 50% of the benchmark problem's word 8-grams.
   - **9 rows dropped**, all matching MATH-500 (7 problems); 2 of these are harmless false positives.
   - No AIME24, AIME25 or AMC23 overlap was found.
   - Details: `reports/decontamination.json`.
3. **Shuffle** the remaining 45,783 rows with `numpy.random.default_rng(1234)`.
4. **Split:**
   - **val** = the first 100 rows (`data/splits/val.parquet`).
   - **pool** = the other 45,683 rows (`data/splits/pool.parquet`), kept in shuffled order.
5. **Trace-purchase order.** The pool order is the order in which traces are "bought":
   - **SFT with n traces** uses `pool[:n]`, so smaller runs are nested inside larger ones.
   - **Pure RL** uses the whole pool as prompts (answers only).
   - **A mixed run** uses `pool[:n]` for SFT and `pool[n:]` for GRPO, so the two sets never overlap. `src/rl_train.py --pool-from n` writes these prompts to `data/rl/from_<n>/`.
   - The **val** problems are never trained on. GRPO uses them only for in-training validation.
6. **Tokenized SFT caches:**
   - Qwen: `data/splits/{val,pool}_sft_tok.parquet`.
   - Llama: `data/splits/llama3/`, written by `EXP=llama-3.2-3b scripts/run_full.sh`.
   - These are rebuildable, so they aren't in git.

**Reproducibility check.** `data/splits/indices.json` (tracked) lists the removed rows, the val rows and the pool rows in purchase order, all as row indices into the raw dataset. Rebuilt splits must match it exactly.
- `tests/test_mix_split.py` checks that SFT and GRPO problems are disjoint and contain no val problem, for every mixed split used (Qwen3-1.7B: n = 14,034 / 28,093 / 42,075; Llama: n = 13,591 / 27,246 / 40,822).

**Benchmarks:**

| Benchmark | Problems | Samples per problem | Reported |
|:--|--:|--:|:--|
| val (held-out Openr1-Math) | 100 | 8 | mean@8, pass@8 (primary metric) |
| MATH-500 | 500 | 4 | mean@4, pass@4 |
| AIME 2024 | 30 | 16 | mean@16, pass@16 |
| AIME 2025 | 30 | 16 | mean@16, pass@16 |
| AMC 2023 | 40 | 16 | mean@16, pass@16 |

**Sampling** (`configs/eval.yaml`): temperature 0.6, top_p 0.95, at most 8,192 response tokens, seed 1234 + problem index.
- Some analysis runs instead use the GRPO rollout sampling (temperature 1.0, top_p 1.0, flag `--temperature 1.0 --top-p 1.0`) and are stored under `eval_results/<EXP>/temp1.0*`.

**Grader** (`src/reward.py`): the last `\boxed{}` after the last `</think>`, checked with `math_verify`. An unclosed `<think>` scores 0.
- The GRPO reward is this same binary correctness score, with no format or length terms.
- On the dataset's own R1 traces the grader scores 97.0% (val), which is the ceiling for every arm.

## Models

**Start points:**

| Base model | Start checkpoint | Preparation |
|:--|:--|:--|
| Qwen3-1.7B-Base | `models/Qwen3-1.7B-Base-init` | `src/init_special_tokens.py` |
| Qwen3-4B-Base | `models/Qwen3-4B-Base-init` | `src/init_special_tokens.py` |
| Llama-3.2-3B | `models/Llama-3.2-3B-plain` | `src/prepare_llama.py` |

The SFT and RL arms of a base model start from the same checkpoint.
- **Qwen3 `-init`:** in the base models, `<think>` and `</think>` share one untrained embedding row. `src/init_special_tokens.py` gives each a distinct initial embedding (the mean of its BPE pieces); every other weight is unchanged.
- **Llama `-plain`:** the weights are unchanged. `src/prepare_llama.py` adds a plain-text prompt template (`System: …\n\nUser: …\n\nAssistant:\n`) and sets the stop tokens. The Llama 3 chat header tokens are untrained in the base model, and with them the model produced gibberish.
- **Shared copies:** all base models are in `resource_allocation_models/base/`.

**Trained checkpoints:**
- **Count:** 153 checkpoints, all in Hugging Face format, under `resource_allocation_models/<EXP>/{sft,rl}/<run>/<label>/`.
- **Manifest:** `MANIFEST.tsv` gives each checkpoint's spend and scores.
- **Which checkpoints exist:**
  - **SFT:** `best` (min val loss; the one GRPO starts from) and `final`. The mixed studies also have `epoch_0.5 … epoch_2.5`.
  - **GRPO:** one checkpoint every $50 of cumulative spend. The highest step is the $500 model.
- **Publishing:** `python src/publish_models.py` (re)builds that folder. It hard-links the files and makes them world-readable.

**Training settings** (`configs/sft.yaml`, `configs/rl.yaml`; unchanged across all runs):

| | SFT | GRPO |
|:--|:--|:--|
| lr | 2e-5, cosine, 3% warmup | 1e-6, constant |
| Batch | 128 sequences per step | 128 prompts × 8 rollouts per step, 4 updates (mini-batch 32) |
| Length | response ≤ 8,192 tokens | rollouts at temp 1.0, top_p 1.0, ≤ 8,192 tokens |
| Stopping | at most 3 epochs; stops at the first rise in val loss | stops when the $ ledger reaches the budget |
| Other | seed 1234 | clip 0.2 / 0.28 (clip-higher), no KL, token-mean loss, seed 1234 |

## Running experiments

Needs:
- 8 GPUs (H200-class; 141 GB each was used).
- A Hugging Face login with Llama access.
- The verl env from the sibling folder `openthoughts3_deepmath`.

```bash
# from the repository root
(cd openthoughts3_deepmath && cp local.env.example local.env && ./setup.sh verl)   # set ENV_ROOT / RAY_TMPDIR in local.env
cd sft-rl_resource_allocation
source scripts/env.sh          # PY = verl env python (override with PY=...); PLOT_PY = python with matplotlib (falls back to $PY)
scripts/prepare_data.sh        # download (pinned), decontaminate, split (seed 1234), tokenize
scripts/test.sh                # unit tests: ledger, grader, split disjointness
```

On this machine you can skip the download and copy the pinned files instead:

```bash
cp -r /nfs_public/alfred/sft2rl-transition-signal/resource_allocation_models/data/raw data/raw
$PY -m src.data splits && $PY -m src.data stats && $PY -m src.data tokenize
```

This reproduces `indices.json`. You can also copy the ready splits from `.../data/splits`.

You also need the base models in `models/`: copy them from `.../resource_allocation_models/base/`, or run `$PY -m src.download all`.

**Launchers.** Each is re-runnable: finished stages are skipped and GRPO resumes from its last checkpoint.

| Script | What it runs |
|:--|:--|
| `EXP=<exp> scripts/run_full.sh` | pure study for one base model: model prep → SFT throughput calibration → SFT plan → 3 pure-SFT runs → pure RL → all evals → report |
| `EXP=<exp>-sft2rl scripts/run_mix.sh` | mixed study: each variant in `configs/exp/<EXP>/mix.yaml` (SFT on `pool[:n]` with a budget of s × $500, then GRPO from SFT `best` on `pool[n:]` with `--prior-usd` = SFT spend) → evals → report |
| `scripts/run_switch_grpo.sh` | Llama 75/25 switch runs: GRPO from SFT epoch 1.5 / 2.5 |
| `scripts/run_transition_analysis.sh` | temp-1.0 val evals, half-epoch SFT reruns, readiness features |
| `scripts/run_temp1_bench.sh` | benchmarks at temp 1.0 on final checkpoints |

**Single stages:**

| Stage | Command |
|:--|:--|
| SFT | `scripts/sft.sh --scenario open_r1_class@1.0 [--budget B] --out runs/<EXP>/sft/<run>` |
| GRPO | `scripts/rl.sh --out runs/<EXP>/rl/<run> [--model <start>] [--pool-from n] [--prior-usd $]` |
| Evaluate one checkpoint | `$PY -m src.evaluate --model <path> --tag <tag>` |
| Evaluate every checkpoint of a run | `$PY -m src.eval_runs --runs runs/<EXP>/rl/<run>` |
| Readiness features | `$PY -m src.readiness --ckpts tag=path,...` |

**New base model:**
1. Add its HF id and revision to `src/download.py`.
2. Add `configs/exp/<name>/{data,sft}.yaml`; copy `configs/exp/llama-3.2-3b` for a non-Qwen tokenizer.
3. Run `EXP=<name> scripts/run_full.sh`.
4. For a mixed study, add `configs/exp/<name>-sft2rl/mix.yaml` (copy an existing one) and run `scripts/run_mix.sh`.

### What is (not) in git

**Tracked:**
- Code, configs, `data/splits/indices.json`, `data/rl/{train,val}.parquet`.
- Reports and plots.
- Evaluation `summary.json` files, including temp-1.0 runs, and readiness `features.json` files.
- Run metadata: `summary.json`, `run_config.json`, `eval_index.json`, `cost.jsonl`, `verl_metrics_*.jsonl`.

**Not tracked** (on NFS, see Quick start):
- Downloads (`data/raw`, `models`) and tokenized caches.
- Weights and checkpoints.
- Per-sample generations (`samples_*.jsonl`, `readiness/*/samples.jsonl`).
- Raw logs.

**Superseded runs:**
- `runs/qwen3-1.7b/_superseded_untrained_tokens/`: runs from before the `<think>` embedding fix.
- `runs/llama-3.2-3b/_superseded_chat_template/`: runs from before the plain-text template.

## Environment

Reuses the verl env built by `../openthoughts3_deepmath/setup.sh`:
- Python 3.12, torch 2.13.0+cu130, vLLM 0.29.0, transformers 5.12.1.
- verl 0.10.0.dev (`volcengine/verl@acad9875` + `../openthoughts3_deepmath/patches/verl.patch`).
- flash-attn 2.8.3, math-verify 0.9.0, latex2sympy2_extended 1.11.0, pandas 3.0.3.

## Pinned revisions (`src/download.py`)

| Item | Repo | Revision |
|---|---|---|
| Training data | `Elliott/Openr1-Math-46k-8192` | `bd025079` |
| Base model | `Qwen/Qwen3-1.7B-Base` | `ea980cb0` |
| Base model | `Qwen/Qwen3-4B-Base` | `906bfd4b` |
| Base model | `meta-llama/Llama-3.2-3B` | `13afe512` |
| MATH-500 | `HuggingFaceH4/MATH-500` | `6e4ed1a2` |
| AIME 2024 | `HuggingFaceH4/aime_2024` | `2fe88a2f` |
| AIME 2025 | `MathArena/aime_2025` | `c94da77e` |
| AMC 2023 | `math-ai/amc23` | `80815d37` |

## Seeds

| What | Seed |
|---|---|
| Decontaminate → shuffle → val (first 100) / pool (rest, in trace-purchase order) | 1234 (`configs/data.yaml`) |
| Evaluation sampling | 1234 + problem index (`configs/eval.yaml`) |
| SFT / RL training | 1234 (`configs/sft.yaml`, `configs/rl.yaml`) |

Every run is a single seed.

## Design notes

- **Formatting.** The model input is the chat template applied to the dataset's `prompt` (system + user) plus the generation prompt.
  - The SFT response is the raw `target` text followed by the end-of-turn token, so training sees exactly what is generated at inference.
  - Benchmark problems use the dataset's single, shared system prompt.
- **Lengths.** The cap is on the response: 8,192 tokens. Prompts can be up to 2,560 tokens; the longest is 2,202. No row is dropped or truncated.
- **Trace tokens** are Qwen3-tokenizer counts of `target`, a proxy for DeepSeek-R1 output tokens (R1's own counts aren't available). Prompt tokens are not charged.
- **Cost.** GPU time is $4 per GPU-hour, for training only. Traces cost $2, $12 or $30 per 1M tokens (`open_r1_class`, `frontier_mid`, `frontier_flagship`). Evaluation is not charged.
  - A mixed run's GRPO ledger starts at its SFT spend, so SFT money left over by early stopping goes to GRPO.
