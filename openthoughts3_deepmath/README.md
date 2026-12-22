# openthoughts3_deepmath — SFT on OpenThoughts3 and GRPO on DeepMath with verl

Full fine-tuning SFT on OpenThoughts3-1.2M, then LoRA GRPO on held-out OpenThoughts3 math
questions, for eight base/instruct models (Qwen3-4B, Qwen3-8B, Qwen2.5-7B, Llama-3.1-8B, each
base and instruct). Hyperparameters follow tinker-cookbook's distillation recipe
(`tinker_cookbook/recipes/distillation`, commit `1c03a20`), with the changes listed below.
Evaluation uses evalchemy on AIME24, AIME25, AMC23, MATH500, GPQADiamond and LiveCodeBenchv5.

This repo holds the scripts, patches and lock files. Datasets, models, checkpoints and the
third-party code are not in it; the steps below rebuild them exactly.

## Main experiment: OpenThoughts3 SFT, then DeepMath GRPO, on Qwen3-4B-Base

How much does GRPO add on top of SFT checkpoints taken at different points of a long SFT run, and
do probe metrics of the SFT checkpoint predict that gain?

| Step | Command | Output |
|---|---|---|
| Data: 400,000-row SFT split, 200 validation questions | `scripts/download.py`, `scripts/prepare_data.py` | `data/sft/`, `data/validation/` |
| Data: DeepMath-103K rows with difficulty ≥ 7, minus eval-set overlaps (32,383 prompts) | `scripts/build_deepmath_hard_data.py` | `data/deepmath/grpo_deepmath_hard.parquet` |
| Full fine-tuning SFT, 6,250 steps | `GPUS=0,…,7 scripts/sft.sh Qwen3-4B-Base`, then `scripts/merge.sh sft Qwen3-4B-Base <step>` | `checkpoints/sft/Qwen3-4B-Base/` |
| LoRA GRPO with DAPO dynamic sampling, 100 steps, from SFT steps 782, 1563, 3125, 6250 | `GPUS=… scripts/grpo_deepmath_dapo.sh Qwen3-4B-Base <sft_step>`, then `scripts/merge.sh grpo_deepmath_dapo Qwen3-4B-Base <sft_step> <rl_step>` | `checkpoints/grpo_deepmath_dapo/` |
| Evaluation (AIME24, AIME25, AMC23, MATH500, GPQADiamond, LiveCodeBenchv5) | `GPUS=… scripts/eval.sh <model dir>` | `eval_results/`; scores without generations are in `eval_results_summary/` |
| Figure: accuracy of each SFT checkpoint and after GRPO from it | `uv run scripts/plot_sft_vs_rl.py Qwen3-4B-Base --stage grpo_deepmath_dapo` | `eval_analysis/grpo_deepmath_dapo/Qwen3-4B-Base_sft_vs_grpo_deepmath_dapo-step100.png` |
| Probe: 32 GRPO prompts and 32 evaluation problems, 16 rollouts each, per SFT checkpoint | `scripts/readiness_probe.py build`, `run`, `analyze`; `scripts/readiness_labels.py` | `probes/readiness/metrics.csv`, `labels.json`, `correlations.csv` |
| Figure: probe metrics against SFT step | `uv run scripts/plot_readiness.py` | `eval_analysis/readiness/2_metrics_vs_sft_step.png` |

Both figure commands and `readiness_labels.py` run without a GPU from the files in this repository.
The probe's raw rollouts (`probes/**/rollouts.parquet`) are not included; `metrics.csv` holds the
values computed from them.

The folder also has further experiments: the other seven models, GRPO on OpenThoughts3 math
(`grpo.sh`), DeepMath GRPO without filtering (`grpo_deepmath.sh`), on-policy distillation
(`opd.sh`), and the batch-size / learning-rate variants under `eval_analysis/grpo_deepmath_dapo_*`.

## Setup (reproduces the original environment exactly)

Tested on Linux x86_64 with NVIDIA H200s (driver 595, CUDA 13.2). Needs `git`, `uv` and a
Hugging Face login with access to the gated Llama-3.1 repos.

```bash
cd openthoughts3_deepmath        # from the repository root
cp local.env.example local.env   # optional: where envs / Ray temp / caches go (see the file)

# 1. Third-party code at pinned commits + patches, then the two virtualenvs (~25 GB)
./setup.sh                       # or step by step: ./setup.sh code | verl | evalchemy

# 2. Data and models at pinned Hugging Face revisions (~28 GB data, ~8 GB answers, ~115 GB models)
PY=$(source scripts/models.sh && echo $VERL_ENV)/bin/python
$PY scripts/download.py data      # OpenThoughts3-1.2M
$PY scripts/download.py omi2      # OpenMathInstruct-2 train split (GRPO reference answers)
$PY scripts/download.py deepmath  # DeepMath-103K (DeepMath GRPO, ~2 GB)
$PY scripts/download.py models    # the eight models

# 3. Split and GRPO set (~25 min; deterministic), then check against the committed fingerprint
$PY scripts/prepare_data.py
$PY scripts/build_grpo_data.py
$PY scripts/build_deepmath_data.py  # DeepMath full set + 20K difficulty-stratified subset (seconds)
$PY scripts/build_deepmath_hard_data.py  # DeepMath difficulty >= 7 (DeepMath DAPO; seconds)
$PY scripts/data_manifest.py      # prints OK for every split if the rebuild is identical
$PY scripts/grpo_order.py         # OK if GRPO would read the DeepMath 20K prompts in the same order
```

`grpo_order.py` builds the dataset and sampler with verl's own code and the data settings of
`scripts/grpo_deepmath.sh` (prompts over 1024 tokens dropped under the start model's chat
template, shuffle seeded with `data.seed=0`), and hashes the first 100 steps x 128 prompts
(12,800). The order follows from the data file, the tokenizer and torch's `randperm`, so run it
in the same verl env as training; it needs `checkpoints/sft/Qwen3-4B-Base/hf/global_step_6250`
for the tokenizer.

Verified on 2026-10-08 by running these steps from a fresh clone: both rebuilt envs match the
originals package for package, the patched third-party trees match, and `data_manifest.py`
reports OK for every split and the GRPO set.

What `setup.sh` pins:

| Component | Version |
|---|---|
| verl | `volcengine/verl` @ `acad9875` + `patches/verl.patch`; env from its `uv.lock` (Python 3.12, torch 2.13.0+cu130, vLLM 0.29.0, transformers 5.12.1, peft 0.19.1, flash-attn 2.8.3); `requirements/verl-freeze.txt` lists the result |
| evalchemy | `mlfoundations/evalchemy` @ `6ed6741` + `patches/evalchemy.patch` |
| lm-evaluation-harness | `EtashGuha/lm-evaluation-harness` @ `4071e18` (the fork evalchemy installs) + `patches/lm-evaluation-harness.patch` |
| evalchemy env | Python 3.10.19, `requirements/evalchemy.txt` (torch 2.13.0+cu130, vLLM 0.30.0, transformers 5.19.0) + the three local packages |

The Hugging Face revisions (dataset, OpenMathInstruct-2, each model) are pinned in
`scripts/download.py`. The launchers put the env's `bin/` on PATH (vLLM's flashinfer kernels
build with its `ninja`).

## Layout

```
setup.sh                 clone + patch third_party/, build envs/
local.env.example        machine-specific paths (copy to local.env; not tracked)
patches/                 changes to verl, evalchemy, lm-evaluation-harness (described below)
requirements/            evalchemy.txt (exact evalchemy env), verl-freeze.txt (reference)
data_manifest.json       fingerprint of the prepared data (scripts/data_manifest.py)
scripts/
  download.py            dataset, OpenMathInstruct-2 and model downloads (pinned revisions)
  prepare_data.py        split OpenThoughts3 by question, stratified by (domain, source)
  build_grpo_data.py     math rows of rl_or_opd + OpenMathInstruct-2 answers -> verl RL parquet
  build_deepmath_data.py DeepMath-103K minus eval-set overlaps -> verl RL parquet, + 20K subset
                         stratified by difficulty
  build_deepmath_hard_data.py  the DeepMath rows with difficulty >= 7 -> verl RL parquet (DAPO run)
  grpo_order.py          check / write the DeepMath GRPO run's prompt order in data_manifest.json
  deepmath_reward.py     DeepMath GRPO reward (+1 / -1, DAPO soft overlong penalty)
  dapo_replay_buffer.py  verl replay buffer with DAPO group filtering + same-score share metrics
  data_manifest.py       check / write data_manifest.json
  sft_dataset.py         verl SFT dataset (chat-template prompt + verbatim response)
  cookbook_math_reward.py, cookbook_math_grading.py   GRPO reward (cookbook MathEnv)
  models.sh              model registry (weights + chat template), env paths, local.env
  sft.sh, grpo.sh        training launchers
  grpo_deepmath.sh       GRPO on the DeepMath 20K subset (DeepMath-1.5B's settings, 100 steps)
  grpo_deepmath_dapo.sh  grpo_deepmath.sh on difficulty >= 7 with DAPO group filtering, lr 1e-4
  opd.sh                 on-policy distillation launcher (cookbook OPD in verl; teacher Qwen3-8B)
  merge.sh               checkpoint -> standalone HF model: export_sft.py (full SFT
                         checkpoint), merge_lora.py (GRPO / OPD LoRA adapter)
  eval.sh                evalchemy launcher
  plot_sft_metrics.py    plot an SFT run's losses, lr and grad norm from its metrics file
  plot_grpo_metrics.py   plot a GRPO run's reward, lengths, truncation, IS weight and step time
  plot_opd_metrics.py    plot an OPD run's KL to the teacher, reward, lengths, truncation and step time
                         (all three plot scripts: step out of the total and estimated time left)
  plot_eval_vs_steps.py  plot an SFT run's val loss and its checkpoints' eval scores (plus the
                         untrained model at step 0) against training step -> eval_analysis/
  plot_eval_vs_rl_steps.py  plot a GRPO / OPD / DeepMath GRPO run's checkpoint eval scores against RL step,
                         with its start model (untrained, or the SFT checkpoint) at step 0 -> eval_analysis/
  plot_grpo_vs_opd.py    GRPO and OPD eval scores vs RL step from one SFT checkpoint, with
                         +-1 SE (rerun noise) error bars -> eval_analysis/
  eval_paired_bootstrap.py  per-question paired bootstrap CIs of GRPO/OPD step N - SFT and
                         OPD - GRPO (evalchemy env) -> eval_analysis/
  slim_eval_results.py   eval_results/ results files minus the model outputs -> eval_results_summary/

Created by setup / downloads / runs (not tracked):
third_party/             verl, evalchemy, lm-evaluation-harness (patched)
envs/                    verl and evalchemy virtualenvs (or $ENV_ROOT)
data/
  OpenThoughts3-1.2M/    raw download (120 parquet shards)
  OpenMathInstruct-2/    train split, for GRPO reference answers
  sft/                   sft.parquet (400,000 rows) + sft.arrow (memory-mapped copy for training)
  validation/            validation.parquet (200 rows) + validation.arrow
  rl_or_opd/             rl_or_opd.parquet (one row per question), grpo_math.parquet (GRPO set)
  extra_openthoughts/    extra_openthoughts.parquet (everything else)
  ot3_question_ids.parquet, split_summary.json
models/
  base_pretrained_models/  Qwen3-4B-Base Qwen3-8B-Base Qwen2.5-7B Llama-3.1-8B
  base_finetuned_models/   Qwen3-4B Qwen3-8B Qwen2.5-7B-Instruct Llama-3.1-8B-Instruct
checkpoints/             sft/<model>/..., grpo/<model>/<init>/...;
                         model_views/<model> = untrained weights + training template (grpo.sh <model> base)
eval_results/            eval.sh results, one folder per model (e.g. Qwen3-4B-Base-sft-step3125)
eval_analysis/           one folder per training setting: sft/<model>_eval_vs_steps.png per SFT run
                         (plot_eval_vs_steps.py); <stage>/<model>-<init>-<stage>_eval_vs_steps.png per RL run
                         (plot_eval_vs_rl_steps.py); grpo_vs_opd/ (plot_grpo_vs_opd.py); bootstrap reports
                         in <stage>/ or <stage>_vs_<stage>/ (eval_paired_bootstrap.py)
eval_results_summary/    (tracked) slim_eval_results.py output: eval_results/'s results files
                         without the generations (scores, config, timing), a few KB each
```

## Patches

`patches/verl.patch` (verl `acad9875`):
1. `optim.lr_scheduler_type=linear` (linear warmup/decay; verl only had constant and cosine).
2. `trainer.save_every_epochs` (SFT trainer and the v1 PPO trainer that `main_ppo` runs) and
   `trainer.test_every_samples` (SFT): save / validate at the first step whose sample count
   reaches each multiple, since 0.5 epoch (1,562.5 steps) is not a whole step. SFT validation
   now uses verl's own `trainer.test_freq=100` (every 100 steps); `test_every_samples` remains
   for runs that want a sample-based schedule (the smoke tests use it).
3. SFT validation runs the whole validation set as one batch with nothing dropped, so
   `val/loss` is the token-weighted mean over all 200 examples (verl dropped the remainder of
   the train batch size). From the same forward pass it also logs `val/loss_math`,
   `val/loss_code` and `val/loss_science`, each the token-weighted mean over that domain's
   validation examples (141 / 42 / 17), when the dataset labels its rows (`loss_groups()` in
   `scripts/sft_dataset.py`).
4. SFT resume from a checkpoint taken at the end of an epoch: verl restored an exhausted
   dataloader and silently skipped the next epoch. It is drained first now.

`patches/evalchemy.patch`: its `faiss-cpu==1.7.4` pin is relaxed to `>=1.8` (1.7.4 is no longer
on PyPI; no evaluated task imports faiss). AIME24, AIME25 and AMC23 submit all 10 repeats in one
generation call instead of one call per repeat (each repeat keeps its seed), so vLLM batches the
300-400 samples together rather than waiting on each repeat's longest sample. GPQADiamond shuffles
each question's four options with a seed from its Record ID: upstream seeded a fresh
`random.Random(42)` per question, so every question got the same permutation and the correct answer
was D on all 198 (a D-leaning model scored high). After the fix the correct letters are A 53, B 49,
C 43, D 53. Scores are not comparable with upstream evalchemy GPQADiamond numbers.

`patches/lm-evaluation-harness.patch`: evalchemy's lm-eval fork predates vLLM 0.30 /
transformers 5. The patch adapts its vLLM wrapper (no `swap_space`; prompts as `TokensPrompt`;
tokenizer via `AutoTokenizer`) and one renamed transformers class. The vLLM wrapper also no
longer splits requests by sampling seed: requests that differ only in seed share one vLLM call,
with one `SamplingParams` (and seed) per request. A combined call returns the same samples as
one call per seed. Scoring code is unchanged.

## Checkpoints

SFT checkpoints are the full FSDP training state (fp32 weights + Adam moments, 47 GB for a 4B
model, ~96 GB for 8B; ~2 min to save for 4B), so any of them can be resumed. GRPO checkpoints
are LoRA-only (`save_lora_only`): adapter + optimizer state, under 1 GB for a 4B model.

## Data split (`scripts/prepare_data.py`, seed 0)

OpenThoughts3 has 1.2M rows but only 65,080 distinct questions (16 responses per math and
science question, ~34-62 per code question). The split is by question, so no question is
shared between validation, SFT and RL. Strata are (domain, source); validation and SFT follow
the dataset's row share per stratum.

| Split | Size | Content |
|---|---|---|
| validation | 200 questions | one random response each |
| sft | 400,000 rows (21,736 questions) | all responses of the chosen questions |
| rl_or_opd | 43,144 questions (every remaining one) | one random response each |
| extra_openthoughts | 756,656 rows | other responses of validation / rl_or_opd questions; `question_split` says which |

50,000 distinct RL questions do not fit next to 400K SFT rows (SFT uses ~21.7K questions), so
rl_or_opd takes all remaining questions: 81.7% math, 8.6% code, 9.7% science (SFT: 70.8 /
20.8 / 8.3), since code has few distinct questions. Filling SFT's exact row
quota can take part of one question per stratum; those rows' leftovers are in extra (listed in
`split_summary.json`). Every original row is in exactly one file.

GRPO needs reference answers, which OpenThoughts3 does not have. GRPO trains on the math
rows of rl_or_opd only, with OpenMathInstruct-2's `expected_answer` matched on problem text
(`scripts/build_grpo_data.py`; for augmented problems that answer is itself a Llama-3.1-405B
majority vote). All 35,270 math questions match; 76 with conflicting answers are dropped,
leaving 35,194 GRPO prompts (274 steps per epoch). Code and science rows stay in rl_or_opd for OPD.

### What the OpenThoughts3 responses contain (measured 2026-10-10)

A row is `difficulty` (code only), `source`, `domain` and `conversations` = [question, one
QwQ-32B response]. There is no answer field: the response's final answer is the teacher's
conclusion and is not verified. Many responses are unfinished: generation hit a length cap and
the text stops mid-sentence (~50-60K characters, about 16K tokens), with no `</think>` and no
answer.

Share of responses that close `</think>` (3,000 random SFT rows): math 30.2%, code 37.0%,
science 86.6%. How SFT sees them (2,000 random SFT rows, tokenized as in training with
max_length 16384 and right truncation):

| Response | Rows | What training sees |
|---|---|---|
| finished, fits in 16,384 tokens | 31.4% | full reasoning, `</think>`, answer, `<\|im_end\|>` |
| finished, longer than 16,384 | 6.1% | cut at 16,384: no answer, no `<\|im_end\|>` |
| unfinished in the dataset | 62.5% | always longer than 16,384, cut there: no answer, no `<\|im_end\|>` |

So no row teaches the model to stop mid-thought (an unfinished text never gets the end-of-turn
token), but only ~31% of rows show a solution being finished and the turn ending; the rest are
16K tokens of reasoning without a conclusion. This is the cookbook recipe as published
(OpenThoughts3, max_length 16384, right truncation). Expect the SFT model to often run long in
GRPO, where rollouts cut at the cap score -0.1 (no boxed answer). Filtering SFT to the
finished rows that fit (~125K rows) would change this, at the cost of departing from the recipe.

The responses are also not usable as GRPO labels. On 1,000 random GRPO questions, the
rl_or_opd response for that question has a boxed answer after its thinking in 30.3% of cases and
any boxed answer in 34.9%; its last boxed answer matches the OpenMathInstruct-2 reference under
the reward's sympy grader in 14.5% of all cases (41.5% of those that give an answer).
Disagreement is partly teacher error (these questions were selected for difficulty) and partly
label noise, since most OpenMathInstruct-2 answers are themselves a Llama-3.1-405B majority vote.

## Hyperparameters

From the cookbook: SFT = `recipes/distillation/off_policy_reasoning.py` with
`supervised/train.py`; RL = the RL loop of `recipes/distillation/on_policy_distillation.py`
(`rl/train.py`), with the math reward of `recipes/math_rl`. Values you set are marked *.

| | SFT | GRPO |
|---|---|---|
| Parameters | full fine-tuning* (fp32 master weights, bf16 compute) | LoRA rank 128*, alpha 32 (Tinker's fixed alpha; scale 0.25) on attention + MLP, on the exported SFT model; rank and lr as in the cookbook's on-policy distillation recipe, for a later OPD run |
| Batch | 128 sequences* | 128 prompts x 4 rollouts = 512 rollouts* |
| Learning rate | 1e-4 peak (the recipe's full fine-tuning rate), linear warmup over 5% of steps* (312), cosine decay to 0* | 1e-4*, constant |
| Optimizer | Adam(W) beta 0.9/0.95, eps 1e-8, wd 0, no grad clipping | same |
| Length | max_length 16384 (longer sequences cut) | prompt + response <= 32768 tokens* (cookbook: 16384 new tokens), prompts <= 1024 tokens |
| Loss | token-mean NLL on the response | Tinker importance_sampling: -(pi/pi_sampler) * A per token |
| Advantage | | reward - group mean (no std), no KL, no entropy bonus |
| Sampling | | temperature 1.0, top_p 1.0 |
| Duration | 2 epochs* = 6,250 steps | 1 epoch* = 274 steps |
| Checkpoints | every 0.25 epoch* (steps 782, 1563, 2344, ..., 6250) | every 25 steps* (25, 50, ..., 250, and 274) |
| Validation | val/loss on 200 rows, and per domain, every 100 steps* (12,800 examples) | none |

GRPO reward (cookbook MathEnv): `0.1 * (format_ok - 1) + correct`, where `format_ok` = the
response ended on a stop token and has a `\boxed{}` after its thinking, and `correct` = the
last `\boxed{}` after the thinking matches the reference under the cookbook's sympy grader.
The prompt is the question plus the cookbook's ` Write your answer in \boxed{} format.`

The warmup and the cosine shape are not in the recipe (it decays linearly with no warmup). With the recipe's 1e-4 and no warmup, full
fine-tuning diverged in a batch-128 test on Qwen3-4B-Base (val loss 1.5 -> 8.3 after the first
update, 15.0 after the second; grad norm 104): Adam's first updates move every weight by about
the learning rate. LoRA did not have this problem because its adapter starts at zero.

Where this differs from the cookbook / Tinker:
- Tinker sums the loss over tokens; verl averages over the batch's tokens. With Adam the two
  give nearly the same updates (only the per-step scale differs).
- The cookbook's distillation recipe uses LoRA for both stages and continues the SFT adapter
  in RL. Here SFT is full fine-tuning and GRPO trains a new LoRA adapter on attention + MLP
  (verl's standard LoRA target for vLLM rollouts); Tinker's LoRA would also cover lm_head.
- The cookbook truncates prompts longer than 1024 tokens; here they are dropped.

How the GRPO loss is set up in verl (`scripts/grpo.sh`): `algorithm.rollout_correction.bypass_mode`
uses vLLM's sampling logprobs as the old policy, and the actor's `policy_loss.loss_mode=bypass_mode`
with `loss_type=reinforce`, token-level IS weights and an effectively infinite threshold gives
`-(pi_theta / pi_sampler) * A`. verl's v1 trainer does not set the actor loss from the
algorithm block, so both are set. The actor uses FSDP2 (verl's FSDP1 LoRA weight sync fails on a
single GPU).

## Chat format

Prompts use each model's HF chat template; base models use their instruct sibling's tokenizer
and template (Qwen3-4B-Base -> Qwen3-4B, Qwen3-8B-Base -> Qwen3-8B, Qwen2.5-7B ->
Qwen2.5-7B-Instruct, Llama-3.1-8B -> Llama-3.1-8B-Instruct), as the cookbook's SFT recipe does
for its base model. The templates are used as they are: Qwen2.5's adds its default system
prompt ("You are Qwen, created by Alibaba Cloud. ..."), Llama-3.1's a "Cutting Knowledge Date"
system header. The response is the OpenThoughts3 text verbatim (starting with `<think>`) plus
the template's end-of-turn token (`<|im_end|>`, `<|eot_id|>`). Exported and merged checkpoints
carry that tokenizer and generation_config (stop tokens), and evalchemy applies the same chat
template. Qwen3-4B(-Base) keep their tied input/output embeddings through full fine-tuning.

## Evaluation

`scripts/eval.sh` runs evalchemy with vLLM (one replica per GPU) and `--apply_chat_template True`.
evalchemy's own settings for these tasks: the prompt `Problem: ... Mark your solution with
\boxed Answer:`, temperature 0.7, up to 32,768 new tokens; AIME24, AIME25 and AMC23 average 10
samples per problem, MATH500 one. GPQADiamond (198 graduate-level multiple-choice science
questions; the answer letter is extracted) and LiveCodeBenchv5 (369 contest problems from the
OpenThoughts copy `mlfoundations-dev/LCBv5-v2`, scored by running the generated program against
the hidden tests on this machine) average 3 samples per problem, with the same temperature and
token limit. max_model_len is 32,768 for every model so results are comparable
(prompt plus output stop at 32,768 tokens): it is the smallest context among the models (Qwen3-4B-Base,
Qwen3-8B-Base and their checkpoints, Qwen2.5-7B-Instruct). Running past a model's config crashes vLLM
mid-generation (device-side assert indexing the RoPE cache), as an earlier 40,960 setting did on
Qwen3-4B-Base.
Other tasks that run without extra setup, by evalchemy's names: HMMT, JEEBench, MMLUPro, CodeElo
(in evalchemy it scores only on the sample tests in the problem statement). HumanEval+ and MBPP+
cap generation at 1,024 tokens, too short for the think format; CodeForces needs a 244 GB
dataset; HLE needs an OpenAI judge. Benchmark datasets download into `HF_HUB_CACHE`
(set it in `local.env` if the default under `~/.cache` is on a full disk).

## Running

```bash
# SFT: checkpoints/sft/<model>/global_step_<N>
GPUS=0,1,2,3,4,5,6,7 scripts/sft.sh Qwen3-8B-Base
scripts/merge.sh sft Qwen3-8B-Base 3125            # export -> checkpoints/sft/Qwen3-8B-Base/hf/global_step_3125

# GRPO from that SFT checkpoint: checkpoints/grpo/<model>/<sft_step>/global_step_<N>
GPUS=0,1,2,3,4,5,6,7 scripts/grpo.sh Qwen3-8B-Base 3125
scripts/merge.sh grpo Qwen3-8B-Base 3125 <grpo_step>
# (DeepMath GRPO the same way: scripts/grpo_deepmath.sh, then scripts/merge.sh grpo_deepmath ...;
#  DeepMath DAPO: scripts/grpo_deepmath_dapo.sh, then scripts/merge.sh grpo_deepmath_dapo ...)

# evaluation (AIME24, AIME25, AMC23, MATH500, GPQADiamond, LiveCodeBenchv5 by default)
GPUS=0,1 scripts/eval.sh checkpoints/sft/Qwen3-8B-Base/hf/global_step_3125
GPUS=0,1 scripts/eval.sh Qwen3-8B-Base             # untrained model, with its training template
```

Plot a run's train / validation loss (per domain), learning rate and grad norm so far; safe while it
trains (uv runs it with matplotlib in a throwaway env):

```bash
uv run scripts/plot_sft_metrics.py checkpoints/sft/Qwen3-4B-Base   # -> metrics_<time>.png next to the metrics file
# GRPO: reward, response length, share cut at the cap, grad norm, IS weight, time per step + ETA
uv run scripts/plot_grpo_metrics.py checkpoints/grpo/Qwen3-4B-Base/1563
# OPD: reverse KL to the teacher, reward (logged only), response length, share cut, grad norm, time per step
uv run scripts/plot_opd_metrics.py checkpoints/opd/Qwen3-4B-Base/1563
# SFT val loss + eval accuracy (mean and per benchmark) of every evaluated checkpoint vs step,
# with the untrained model at step 0 -> eval_analysis/sft/<model>_eval_vs_steps.png
uv run scripts/plot_eval_vs_steps.py Qwen3-4B
# GRPO vs OPD from SFT step 1563 -> eval_analysis/grpo_vs_opd/Qwen3-4B-Base-sft1563_grpo_vs_opd.png, and the
# paired bootstrap of their differences -> eval_analysis/grpo_vs_opd/Qwen3-4B-Base-sft1563_grpo_vs_opd_bootstrap.md
uv run scripts/plot_grpo_vs_opd.py Qwen3-4B-Base 1563
(cd third_party/evalchemy && $ENV_ROOT/evalchemy/bin/python ../../scripts/eval_paired_bootstrap.py Qwen3-4B-Base 1563)
# an RL run's checkpoints vs RL step, start model at step 0 -> eval_analysis/<stage>/<model>-<init>-<stage>_eval_vs_steps.png
uv run scripts/plot_eval_vs_rl_steps.py Qwen3-4B-Base base --stage grpo_deepmath   # or: Qwen3-4B-Base 1563 --stage grpo
```

Launchers resume from the latest checkpoint when re-run. Metrics go to
`<checkpoint dir>/metrics_<time>.jsonl`; add wandb with `LOGGER='[console,file,wandb]'`.
GPU count for SFT must divide 128 and 200 (1, 2, 4 or 8). Full fine-tuning keeps ~16 bytes per
parameter of weights, gradients and Adam state, split across the GPUs: a 4B model peaked at 77 GB
on a single H200; 7-8B models on 2 GPUs are untested (`MAX_TOKENS_PER_GPU=16384` lowers activation
memory). `CKPT_ROOT=/elsewhere` redirects checkpoints (used for the smoke tests).

## Smoke tests (2026-10-08, one H200)

Shrunk runs of the real launchers (logs not included):

- Full fine-tuning SFT, 4 steps, Qwen3-4B-Base and Qwen3-4B: val/loss and checkpoints at the
  scheduled steps; the LR followed the configured schedule (that run used a 250-step warmup
  and linear decay; the real run uses 312 warmup steps and cosine decay); same speed as LoRA
  (286 s per 128-sequence step vs ~278 s). Resume from mid-epoch and from an epoch boundary
  continue correctly (tested with LoRA; the resume code is the same).
- Export: the HF model equals the checkpoint's weights (bf16), keeps tied embeddings for
  Qwen3-4B, and carries the template's stop tokens.
- GRPO, 4 steps from an exported full fine-tuning model (Qwen3-4B) and from `base`: rank-32
  adapter (rank 128 since; re-checked with a 4-step run), mean-centered advantages, IS weights (mean 1.000, none truncated), checkpoints at the
  0.2-epoch steps; the GRPO adapter merges onto the SFT model, which loads in vLLM.
- evalchemy: MATH500 (debug, 2 problems) on Qwen3-4B solves 2/2 with the chat template applied.

Estimated full SFT time (2 epochs, 6,250 steps). Measured: 286 s per 128-sequence step for
Qwen3-4B full fine-tuning on one H200, and ~79 s on four (about 5.7 days for the run). Larger models are scaled by training FLOPs at the same
efficiency, and a sampled length distribution (mean ~14.8K tokens, 67% at the 16,384 cap) is
used to account for the slowest GPU in each step. FSDP communication between GPUs was not
measured (the smoke tests used one GPU) and is not included:

| Model | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---|---|---|
| Qwen3-4B / -Base | 10.6 d | 5.5 d | 2.9 d |
| Qwen2.5-7B / -Instruct | 13.7 d | 7.0 d | 3.6 d |
| Llama-3.1-8B / -Instruct | 15.0 d | 7.7 d | 4.0 d |
| Qwen3-8B / -Base | 15.9 d | 8.2 d | 4.2 d |

GRPO speed was not measured at 32K-token rollouts. A first run on Qwen3-4B-Base SFT step 1563 with
16,384-token rollouts raised training reward (0.06 -> 0.35 by step 149) mostly by shortening
responses (15K -> 7K tokens), and lowered AIME24 at 32K eval (46.3 -> 39.7 at step 55, 26.3 at
step 110); rollouts are now capped at 32,768 tokens like the eval.
