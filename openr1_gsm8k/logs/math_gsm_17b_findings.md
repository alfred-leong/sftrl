# math-gsm 1.7B — findings

Arm `sft2rl/math-gsm`, tree `merged/gsm8k-qwen3-17b`. **3 SFT seeds × 20 checkpoints**
(steps 11–228, identical grid and token counts to the 0.6B arm), each checkpoint given its
own GRPO run of 1000 optimizer steps. Base `Qwen/Qwen3-1.7B-Base`.

Everything the 0.6B arm has, run the same way: both probe corpora (`gen` = 64 held-out
RL-training prompts, `gen_sft` = 64 held-out SFT-validation prompts), 64 samples per prompt
at temperature 1.0 / top_p 1.0, `max_tokens` 768, gsm8k exact-match; embeddings, k-resolved
curves, pooled-α UMPIRE. Two target variants: all 3 benchmarks (GSM8K included) and SVAMP+MultiArith
(`no_gsm8k/`, GSM8K excluded). Figures in `results_updated_17b/`.

Data under `~/maplecg_nfs_public/daohieu/sft2rl-transition-signal/math-gsm-17b` (our own
account, not the 0.6B tree). Switch arms with `GSM_ARM=17b`.

## 1. The step-then-plateau shape replicates, more sharply

| | 0.6B | 1.7B |
|---|---|---|
| ck11 → plateau | 0.673 → ~0.76 | 0.656 → ~0.84 |
| full range | 0.0989 (6.9 eval stderr) | **0.1878 (14.7 stderr)** |
| ramp ends | ~ck57 | **~ck33** |
| plateau range (ck57+) | 0.0207 | 0.0174 |
| oracle (3-seed mean) | ck125 | **ck68** |
| ANOVA ck57+ | F(15,32) = 1.71, p = 0.100 | F(15,32) = 1.87, p = 0.068 |

The bigger model converges in fewer SFT steps (formatting is learned by ck33: terminated_frac
0.958 vs the 0.6B still at 0.005) and gains more from SFT overall.

## 2. The headline: past ck57, more SFT makes post-RL *worse* — but only on GSM8K

On the 0.6B, the plateau was flat: past the ramp, extra SFT neither helped nor hurt the RL
that followed. **On the 1.7B it hurts.** Post-RL falls from ck57 to ck228, and all three SFT
seeds agree:

| target | post-RL ck57 → ck228 | ρ(post-RL, −step) per seed | mean | same sign? |
|---|---|---|---|---|
| all 3 (GSM8K in) | 0.8404 → 0.8307 | +0.484, +0.665, +0.337 | **+0.495** | **yes** |
| SVAMP+MultiArith (GSM8K out) | 0.8789 → 0.8811 | +0.212, +0.067, +0.262 | +0.180 | yes, but one seed ≈ 0 |
| 0.6B, all 3 | 0.7507 → 0.7581 | +0.187, −0.196, −0.033 | −0.014 | **no** |
| 0.6B, GSM8K out | 0.8239 → 0.8278 | +0.194, −0.342, −0.018 | −0.056 | **no** |

ρ is Spearman between a checkpoint's SFT step and the post-RL score of the policy trained
from it, over the 16 plateau doses. A positive ρ against −step means *later checkpoints give
worse RL*.

Read the seeds, not the mean. On the 0.6B the three seeds **disagree on the direction** under
both targets — that is what "the plateau is flat" looked like. On the 1.7B with GSM8K in, all
three agree and every one is substantial (0.34–0.67). Take GSM8K out and the signs still
agree but the magnitudes collapse to 0.07–0.26, with seed2 essentially at zero.

The plateau ANOVA (SFT seed as replicate) says the same:

| | 0.6B | 1.7B |
|---|---|---|
| all 3 | F(15,32) = 1.71, p = 0.100 | F(15,32) = **1.87, p = 0.068** |
| GSM8K out | F(15,32) = 1.19, p = 0.329 | F(15,32) = 1.41, p = 0.199 |

Removing GSM8K moves the 1.7B from p = 0.068 to p = 0.199, i.e. away from significance.
Plateau range against eval stderr: 0.0174 = 1.37 stderr with GSM8K, 0.0167 = 1.20 without.

**What this means in practice.** The 0.6B conclusion — *after the ramp, which checkpoint you
hand to RL barely matters* — still holds at 1.7B for genuinely held-out benchmarks. The 1.7B
adds a narrower exception: continuing to SFT on a distribution buys nothing post-RL on that
same distribution and costs about a point over the range tested. That is an in-distribution
statement, not a general "stop SFT early" rule — §4 shows no signal beats simply knowing the
step number, and §5 rules out the mechanism that would have explained it.

## 3. Signals on the plateau (SFT-data probe, signed ρ over 16 doses, per seed)

| signal | seed1 | seed2 | seed3 | mean | same sign? | | GSM8K out: mean | same sign? |
|---|---|---|---|---|---|---|---|---|
| −step (a lower step number) | +0.484 | +0.665 | +0.337 | **+0.495** | yes | | +0.180 | yes |
| logdet_term@64 | −0.485 | −0.600 | −0.387 | **−0.491** | yes | | −0.123 | **no** |
| predictive_entropy@64 | +0.366 | +0.607 | +0.411 | **+0.461** | yes | | +0.136 | yes |
| pass@1 | −0.426 | −0.555 | −0.343 | **−0.441** | yes | | −0.107 | **no** |
| train_loss | +0.459 | +0.562 | +0.293 | **+0.438** | yes | | +0.169 | yes |
| token_entropy@64 | +0.406 | +0.548 | +0.346 | **+0.433** | yes | | +0.144 | yes |
| tail_mass@64 | +0.406 | +0.570 | +0.311 | **+0.429** | yes | | +0.112 | yes |
| grad_available@16 | +0.473 | +0.541 | +0.221 | **+0.412** | yes | | +0.177 | yes |
| UMPIRE@64 | +0.413 | +0.500 | +0.222 | **+0.378** | yes | | +0.245 | yes |
| pass@64 | −0.261 | +0.140 | +0.264 | +0.048 | **no** | | +0.128 | **no** |
| validation_loss | −0.239 | +0.199 | −0.060 | −0.033 | **no** | | +0.080 | **no** |

With GSM8K in the target, **9 of 11 signals agree in sign across all three seeds** and reach
0.38–0.49 — the first time anywhere in this project that the uncertainty family tracks a
plateau at all. Take GSM8K out and the magnitudes fall to 0.11–0.25 and two more signals lose
sign agreement.

`pass@64` and `validation_loss` never work, in either arm or target: their seeds disagree on
direction. `pass@64` is saturated again (0.93–0.98 across the plateau), the same defect as
the 0.6B.

## 4. But every working signal is a step counter, and none beats it

On the plateau, |ρ| with the step number itself:

| logdet_term@64 | tail_mass@64 | predictive_entropy@64 | pass@1 | token_entropy@64 | train_loss | grad_available@16 | UMPIRE@64 |
|---|---|---|---|---|---|---|---|
| 0.945 | 0.921 | 0.916 | 0.907 | 0.896 | 0.890 | 0.812 | 0.775 |

Every one of them is 0.78–0.95 correlated with "how many SFT steps have elapsed". Against the
step number directly (|ρ| vs post-RL, target = all 3, per seed):

| signal | seed1 | seed2 | seed3 | mean | beats −step in how many seeds? |
|---|---|---|---|---|---|
| **−step** | 0.484 | 0.665 | 0.337 | **0.495** | — |
| logdet_term@64 | 0.485 | 0.600 | 0.387 | 0.491 | 2 of 3 |
| predictive_entropy@64 | 0.366 | 0.607 | 0.411 | 0.461 | 1 of 3 |
| pass@1 | 0.426 | 0.555 | 0.343 | 0.441 | 1 of 3 |
| train_loss | 0.459 | 0.562 | 0.293 | 0.438 | 0 of 3 |
| grad_available@16 | 0.473 | 0.541 | 0.221 | 0.412 | 0 of 3 |
| UMPIRE@64 | 0.413 | 0.500 | 0.222 | 0.378 | 0 of 3 |

**No signal beats knowing the step number.** logdet_term@64 is the only one that comes close,
and it wins in 2 seeds of 3 by margins (0.001, −0.065, +0.050) far smaller than the
seed-to-seed spread of either quantity. Everything that "works" on this plateau works by
proxying elapsed training, and the step number is free.

Read §3 as *"these signals detect how much SFT has happened"*, not *"these signals select a
checkpoint"*.

## 5. A mechanism proposed and rejected

The tempting story is that over-SFT saturates the reward groups and starves GRPO's gradient:
per-sample accuracy rises on the plateau (pass@1 0.566 → 0.620) while the fraction of prompts
with a non-degenerate group falls (grad_available@16 0.934 → 0.908), and post-RL falls with it.

**That story does not survive the obvious test.** GRPO's gradient comes from the RL-training
prompts, so the effect must appear when gradient availability is measured *there*:

| target | probe corpus | ρ(grad_available@16, post-RL) | |
|---|---|---|---|
| all 3 | **RL-data** | −0.038 [−0.297, +0.237] | no |
| all 3 | SFT-data | +0.412 [+0.070, +0.675] | yes |
| SVAMP+MultiArith | **RL-data** | −0.093 [−0.327, +0.153] | no |
| SVAMP+MultiArith | SFT-data | +0.177 [−0.186, +0.465] | no |

And the quantity barely moves where it would have to: on RL-data prompts grad_available goes
0.844 → 0.837 across the whole plateau, versus 0.934 → 0.908 on SFT-data prompts.

The surviving description is plainer: these SFT-prompt signals measure **how far the model has
over-fitted to the SFT distribution**, and that predicts post-RL degradation on the benchmark
sharing that distribution. Nothing here establishes causation.

## 6. A confound that killed a result

`post-SFT benchmark` looked like a strong plateau predictor (ρ = +0.467, CI excluding 0). But
post-SFT and post-RL are scored on the **identical 900 problems**. On disjoint splits:

| how the two sides are scored | correlation on the 1.7B plateau | distinguishable from zero? |
|---|---|---|
| both on all 3 benchmarks — **the same 900 problems** | +0.467 | yes |
| post-SFT on GSM8K → post-RL on SVAMP+MultiArith — **disjoint problems** | +0.073 | no |
| post-SFT on SVAMP+MultiArith → post-RL on GSM8K — **disjoint problems** | +0.311 | no |

Most of it is shared problem-set idiosyncrasy. `train_loss` is immune (computed on SFT data,
disjoint from every eval problem), which is why its number survives.

## Limits

- **No p00.** There is no GRPO run on the un-finetuned 1.7B base — the repo carries
  `merged/gsm8k-qwen3-06b/base/RL-metrics.json` and no 1.7B counterpart. The p00 signal
  values exist (base was merged and probed) but the target does not, so every p00-inclusive
  figure is skipped here and the two arms are **not comparable on a 21-dose basis**.
  *Ask the author for: GRPO on raw `Qwen3-1.7B-Base`, 0 SFT steps, same 1000 optimizer steps.*
- **One GRPO run per (checkpoint, SFT seed)**, as in the 0.6B arm. RL seed variance is
  unmeasured and confounded with the SFT-seed term in every ANOVA.
- **n = 16 plateau doses**, consecutive checkpoints of one run, so autocorrelated: the
  effective n is below 16 and the CIs are optimistic.
- A **GSM8K-alone** target variant was run and then dropped: a single 300-problem benchmark
  carries ~2x the eval stderr of the 3-benchmark mean (0.0282 vs 0.0127), so it bought a
  noisier target for a contrast the in/out pair above already makes. Its numbers are not
  retained.

## Code hazards found while building this

The two arms share dose names (`ck11`…`ck228`) and JSON schema, so **every cross-arm mix-up
fails silently and yields plausible numbers**. Four hardcoded 0.6B paths were found on the
analysis path; each would have produced wrong 1.7B results with no error:

| where | what it would have done |
|---|---|
| `plots.py` ×3 (p00 anchor) | anchored 1.7B p00 to the **0.6B base model's** post-RL score |
| `plots.py` (`load()` LOSS) | plotted the **0.6B's** train/validation losses against 1.7B targets (ck57 train_loss 0.619 vs 0.475) |
| `targets.py` (`D`) | made `fit_alpha` correlate 1.7B series against **0.6B** post-RL targets |
| `make_matrix` / `run_curves` / `fit_alpha` (`--gen` defaults) | bare invocation reads the other arm's tree |

All now scoped by the single `GSM_ARM` switch; `include_p00` is dropped rather than faked when
an arm has no base run. 0.6B figures verified byte-identical after every fix.

Also: `pgrep -f "<script>.sh"` inside a waiter matches the waiter's **own** command line and
loops forever. Third occurrence of a pgrep self-match in this project.
