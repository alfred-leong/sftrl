# math-gsm — findings

Arm `sft2rl/math-gsm`. **3 SFT seeds × 20 checkpoints** (steps 11–228), each checkpoint
given its own GRPO run (1000 optimizer steps). Target is **post-RL**: the held-out
benchmark score of the policy that RL produces from that checkpoint.

Two probe corpora, both run end to end on all 3 seeds:

- `gen` — 64 held-out **RL-training** prompts
- `gen_sft` — 64 held-out **SFT-validation** prompts (`SFT-probe-64.jsonl`)

Two target variants: all 3 benchmarks and **excluding GSM8K**
(`results_updated/no_gsm8k/`) — the GSM8K test set is close to the SFT training
distribution, so the in/out pair isolates that overlap (§8).

Probe settings: 64 prompts × 64 samples, temperature 1.0 / top_p 1.0, `max_tokens` 768,
graded by exact numeric match after the final `####` (the author's grading rule).

> This supersedes the earlier single-seed / RL-data-only version of this document. The
> numbers below are all 3-seed means unless stated otherwise.

> **A 1.7B arm now exists** (`logs/math_gsm_17b_findings.md`, figures in
> `results_updated_17b/`). It replicates the step-then-plateau shape and the flat plateau on
> held-out benchmarks, and adds a GSM8K-only exception. Switch arms with `GSM_ARM=17b`.

---

## 1. The headline: the target is a step, and the plateau is flat

Post-RL, 3-seed mean:

| ck11 | ck22 | ck33 | ck45 | ck57 | … | ck125 | … | ck228 |
|---|---|---|---|---|---|---|---|---|
| 0.6726 | 0.7159 | 0.7393 | 0.7322 | 0.7507 | | **0.7715** | | 0.7581 |

Almost all the movement is in the first four checkpoints:

| | range | in eval stderr (0.0144) |
|---|---|---|
| all 20 doses | 0.0989 | 6.9× |
| ck57+ plateau (16 doses) | **0.0207** | 1.4× |

One-way ANOVA over doses, SFT seed as replicate:

| subset | F | between-dose sd | within-dose sd |
|---|---|---|---|
| all 20 | F(19,40) = 14.96 | 0.0396 | 0.0102 |
| excl ck11 | F(18,38) = 6.30 | 0.0237 | 0.0094 |
| **ck57+** | **F(15,32) = 1.71** | 0.0109 | 0.0083 |
| ck57+, excl GSM8K | **F(15,32) = 1.19** | 0.0091 | 0.0084 |

p-values, in row order: 1.3e-12, 9.9e-07, **0.099**, **0.328**.

**On the plateau the between-checkpoint differences are not separable from noise.**
F = 1.71 (p = 0.099), and dropping GSM8K from the target gives F = 1.19 (p = 0.328) —
further from significance, not closer. **Neither target resolves the plateau.** The working conclusion is that **after ~ck57 it does not much matter which
checkpoint you hand to RL.**

Caveat on the "within-dose" term: each (dose, SFT-seed) cell holds exactly one GRPO run,
so that sd conflates SFT-seed effect with RL-seed noise and cannot be split. See Limits.

## 2. How precisely can we measure any of this?

ρ here is a rank correlation over **20 checkpoints**, and with 3 SFT seeds the honest
precision statement is the seed-to-seed spread. |ρ| vs post-RL over all 20 doses, per seed:

| signal | seed1 | seed2 | seed3 | mean | min–max | spread |
|---|---|---|---|---|---|---|
| SFT pass@64 | 0.441 | 0.617 | 0.707 | 0.588 | [0.441, 0.707] | **0.266** |
| RL pass@64 | 0.250 | 0.544 | 0.553 | 0.449 | [0.250, 0.553] | **0.303** |
| SFT UMPIRE@64 | 0.371 | 0.619 | 0.450 | 0.480 | [0.371, 0.619] | **0.248** |
| train_loss | 0.402 | 0.593 | 0.524 | 0.506 | [0.402, 0.593] | **0.191** |
| validation_loss | 0.463 | 0.432 | 0.446 | 0.447 | [0.432, 0.463] | 0.031 |

**One signal varies more across SFT seeds than the signals differ from each other.** The whole
spread of the means above is 0.141 (0.447 → 0.588); the seed spread on a *single* signal is
0.19–0.30. So the vertical ordering of signals in `*_rho_families.png` carries little
information, and any claim of the form "signal A beats signal B" needs the per-seed columns,
not the mean.

`validation_loss` is the exception — it is remarkably stable across seeds (spread 0.031),
because it is a property of the SFT run rather than of sampled generations.

What *is* established, using the seed structure directly: **cross-seed sign agreement is
74/74** signals on the SFT-data probe — every signal points the same direction in all three
SFT seeds. Direction is stable; magnitude and ranking are not. (Contrast the openr1 arm,
where signs collapsed.)

## 3. ρ over all 20 doses measures the ramp, not the decision

Because the target is a step, a ρ over all 20 doses is mostly answering *"can the signal
tell that ck11/ck22/ck33 are undertrained?"* — which everything can. Restricting to the
plateau, where the choice actually lives, collapses every signal:

| signal (SFT-data probe) | all 20 | ck57+ | ck68+ |
|---|---|---|---|
| pass@64 | 0.588 | 0.256 | 0.194 |
| mean_reward_std | 0.507 | 0.279 | 0.276 |
| terminated_frac | 0.536 | 0.283 | 0.239 |
| UMPIRE@64 | 0.480 | 0.210 | 0.246 |
| tail_mass@64 | 0.473 | 0.171 | 0.199 |
| train_loss | 0.506 | 0.164 | 0.140 |
| prompt_pass_rate | 0.457 | 0.141 | 0.166 |
| validation_loss | 0.447 | 0.047 | 0.213 |

**Any headline ρ in the 0.45–0.60 band should be read as "detects undertrained
checkpoints", not "selects a good checkpoint".**

## 4. Why pass@64 leads the ρ table — shape, not information

Over the plateau the target is flat: ρ(target, step) = **+0.014**. Compare each signal's
own drift against the step counter on the same doses:

| pass@64 | mean_reward_std | terminated_frac | train_loss | UMPIRE@64 | tail_mass@64 | prompt_pass_rate |
|---|---|---|---|---|---|---|
| **+0.164** | +0.354 | +0.777 | −0.802 | −0.874 | −0.942 | +0.932 |

The uncertainty and loss signals keep sliding monotonically with training step long after
the target stopped moving — over this range they are proxies for *how many steps have
elapsed*. That is a **systematic** error across exactly the 16 checkpoints where the
decision is made, not random noise that averaging removes.

pass@k saturates, and the target also saturates. **pass@64 wins on ρ by being less
informative in the same places the target is flat.** Its lead comes from the *shape* of the
curve matching the target's flatness, not from carrying more information about it.

The clean control is `prompt_pass_rate` — the same measurement without the max over 64
samples. It is genuinely better resolved on the plateau (per-sample accuracy 0.336 → 0.425
across ck68…ck204, vs pass@64 pinned at 63/64) and it does **worse** (0.141 vs 0.256),
precisely because being well resolved means tracking the step counter.

## 5. Why "pick argmax pass@64" does not work operationally

At 64 prompts × 64 samples with per-sample accuracy ~0.39, pass@64 saturates:

| dose | per-sample acc | prompts never solved (0/64) | pass@64 |
|---|---|---|---|
| ck68 | 0.336 | 1 | 0.9844 |
| ck125 | 0.390 | 1 | 0.9844 |
| ck193 | 0.411 | 1 | 0.9844 |
| ck204 | 0.425 | 1 | 0.9844 |

**On the plateau pass@64 is counting one impossible prompt.** Only 7–9 distinct values
across 20 doses. The 3-seed mean maximum is a **three-way tie** — ck125, ck193 and ck204
all sit at exactly 63/64. ck125 happens to be the oracle (0.7715), but ck193 is 0.7515,
near the bottom of the plateau. *"pass@64 picks the oracle"* was a tie broken by list
order and should not be reported as a result.

**The one principled reason to keep this family**: `pass@64` and `grad_available@64` are
bit-identical on all 20 doses of all 3 seeds — no probe prompt is ever solved 64/64. So
pass@64 here *literally is* the fraction of prompts on which a GRPO group of 64 has
non-zero advantage: not a proxy for RL headroom but RL headroom itself under this sampler.
That also explains the saturation — once ~63/64 prompts are trainable it cannot rise
further. (The two differ at smaller k: ρ 0.503 vs 0.458 at k=8.)

## 6. k buys nothing

`*_rho_vs_k.png`. For the k-independent family (`tail_mass`, `token_entropy`,
`predictive_entropy`, `quadratic_entropy`) ρ is flat across the whole k ladder in every seed
— e.g. `tail_mass` 0.477 at k=1 and 0.473 at k=64 — so **k=1 is the correct operating
point**, which is what theory predicts: k only shrinks estimator noise on a fixed population
value.

For pass@k the k=64 rise is consistent in direction — pass@64 beats pass@32 in all three
seeds (0.441 vs 0.273, 0.617 vs 0.605, 0.707 vs 0.609) — but with only 3 seeds that is the
strongest result available and still weak evidence, and seed2's margin is 0.012. On RL-data
prompts the rise does not occur at all (0.449 at k=1, 0.449 at k=64).

## 7. UMPIRE: composite vs its parts

α fitted as |median(logdet)/median(quadratic)| on a 10% dev split, pooled and frozen.
α is stable across seeds (k=64: 6.486 / 6.124 / 6.140). At k=1 α ≈ 9.5e-09, which is why
`logdet_term@1` is constant to 9 significant figures and is dropped by the degeneracy guard.

| k | α (3-seed mean) | logdet | quadratic | UMPIRE | ck57+ logdet | ck57+ quad | ck57+ UMPIRE |
|---|---|---|---|---|---|---|---|
| 2 | 2.023 | 0.422 | 0.459 | 0.422 | 0.109 | 0.210 | 0.197 |
| 4 | 3.570 | 0.391 | 0.482 | 0.452 | 0.162 | 0.164 | 0.180 |
| 8 | 4.568 | 0.422 | 0.493 | 0.489 | 0.216 | 0.174 | 0.206 |
| 16 | 5.186 | 0.413 | 0.493 | 0.513 | 0.167 | 0.171 | 0.179 |
| 32 | 5.757 | 0.385 | 0.473 | 0.479 | 0.194 | 0.160 | 0.211 |
| 64 | 6.250 | 0.399 | 0.465 | 0.480 | 0.201 | 0.175 | 0.210 |

Over all 20 doses the quadratic term alone matches or beats the composite at every k
except 16 and 32 — the log-det adds little. On the plateau all three are ~0.2, i.e. all
noise. Differences within a row are far smaller than the seed-to-seed spread on any one of
them (§2); read this table as
"nothing separates these", not as a ranking.

## 8. Corpus and target choice

Two target variants, both on the SFT-data probe. GSM8K test is the same distribution as the
SFT train/val splits, so including vs excluding it tests whether signals score by
distributional overlap rather than by predicting RL.

| | all 3 (GSM8K in) | SVAMP+MultiArith (GSM8K out) |
|---|---|---|
| problems behind the target | 900 | 600 |
| eval stderr | 0.0144 | 0.0156 |
| mean level | 0.751 | 0.823 |
| oracle (3-seed mean) | ck125 | ck125 |
| full range | 0.0989 | 0.1089 |
| plateau range (ck57+) | 0.0207 | 0.0156 |
| ANOVA all 20 | F = 14.96, p = 1.3e-12 | F = 18.33, p = 4.3e-14 |
| ANOVA ck57+ | F = 1.71, p = 0.100 | F = 1.19, p = 0.329 |
| ρ(target, step) on ck57+ | +0.014 | +0.056 |

The plateau is flat under both: dropping GSM8K takes the plateau ANOVA from F = 1.71
(p = 0.100) to F = 1.19 (p = 0.329), i.e. further from significance, not closer.

|ρ| vs post-RL by target (3-seed mean):

| signal | all 20, GSM8K in | all 20, GSM8K out | | ck57+, GSM8K in | ck57+, GSM8K out |
|---|---|---|---|---|---|
| pass@64 | 0.588 | 0.609 | | 0.256 | 0.291 |
| UMPIRE@64 | 0.480 | 0.484 | | 0.210 | 0.185 |
| tail_mass@64 | 0.473 | 0.473 | | 0.171 | 0.243 |
| train_loss | 0.506 | 0.440 | | 0.164 | 0.161 |
| validation_loss | 0.447 | 0.424 | | 0.047 | 0.052 |

**A mild contamination signature, in the loss signals only.** `train_loss` and
`validation_loss` are pure SFT-distribution quantities, and they are the only signals that
score *worse* once GSM8K is removed (0.506 → 0.440; 0.447 → 0.424). Every generation-based
signal is unchanged or improves — pass@64 rises 0.588 → 0.609. So the overlap worry applies
to the loss baselines rather than to the probe, which is the opposite of what motivated the
split. All of these gaps are far smaller than the seed spread on a single signal (§2), so this
is a direction to check
with more doses, not a finding.

A **GSM8K-alone** variant was also run and then dropped: one 300-problem benchmark carries
~2x the eval stderr of the 3-benchmark mean, so it bought a noisier target for a contrast
this pair already makes.

**Probe corpus.** SFT-data vs RL-data changes ρ (0.588 vs 0.449 for pass@64) but not
significantly (CI [−0.089, +0.367]), and does not move where the ramp ends. Sampled vs greedy
decoding *does* move things — the author's greedy protocol puts the onset at ck45, our
sampled probe at ~ck57–ck68.

## Limits

- **One GRPO run per (checkpoint, SFT seed).** RL seed variance is unmeasured and is
  confounded with the SFT-seed term in every ANOVA above. This is the binding limitation:
  it is what stops us saying whether the plateau is genuinely flat or merely unresolved.
- **n = 20 doses**, and they are consecutive checkpoints of one run, so they are
  autocorrelated, so the effective n is below 20 and every spread quoted here understates the
  true uncertainty.
- **pass@64 is saturated** on this probe set; any conclusion drawn from its argmax is a
  tie-break. A harder probe set (or lower temperature) would be needed to give it range.
- **Self-encoding.** Each dose embeds in its own representation space, so a dose-to-dose
  UMPIRE move is partly the encoder moving.
- **Small-k UMPIRE is draw-sensitive** — estimators agree exactly at k=64 (no subsampling)
  but differ by up to 0.20 at k=2.

## Next experiment

Not more k, not more signals. **RL seed replication on ~5 plateau checkpoints** (say ck68,
ck102, ck125, ck171, ck228 × 3–5 GRPO seeds) to establish the RL noise floor. Until that
exists, "the plateau is flat" and "we cannot see the plateau" are indistinguishable, and
every signal comparison here is bounded by that ambiguity.

## Code defects found while building this

| where | defect |
|---|---|
| `merge.py` | untie guard read only `modules_to_save`; these adapters put `lm_head` in `target_modules`, so it never fired. The author's version fixes it by cloning the head before the merge — adopted. |
| `math_reward` | grades in a subprocess that swallows every exception as `0.0`. A broken `math_verify` import scored every completion 0 without raising. |
| shim | the full `mathverifylib` shadows the env's `regex`/`nltk`, surfacing as an empty ANTLR version string. `mathverify_min` symlinks only what each env lacks. |
| `make_matrix` (ours) | ranks broke ties by array order, so a constant column correlated with anything monotone in training; and `logdet_term@1` (5e-09 ± 2.5e-18) evaded exact-tie detection. Now tie-aware plus a relative-spread guard. |
| verify gate (ours) | absolute logit delta, then exact argmax agreement — both fail correct bf16 merges. Now KL plus argmax at decisive positions only. |

## Claims withdrawn from the previous version of this document

- *"pass@64 picks ck125, the oracle, rank 1"* — three-way tie at 63/64 broken by list order (§5).
- *"train_loss beats every generation signal except pass@64"* — smaller than the seed-to-seed
  spread on either signal (§2).
- *"pass@64 is the best signal"* — no pairwise difference is significant (§2); its ρ lead is
  a consequence of its shape matching the target's flatness, not of extra information (§4).
- The single-seed RL-data ρ table and pick table from the old version are superseded by
  the 3-seed results above.
