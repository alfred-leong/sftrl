# Related work — is "within-group reward variance as a stop-SFT signal" already known?

Context: our FINDINGS §E result is that the **post-SFT model's within-group reward variance on the
RL prompts** (`mean_reward_std`; equivalently the gradeable/`learnable` fraction and pass@16) is the
best cross-domain predictor of the post-RL held-out endpoint (pooled Spearman +0.82; strong in both
IF and math), while SFT-only accuracy, SFT val loss, and termination fraction fail. This note records
what the literature already establishes vs. where our framing appears to be a novel synthesis.

> Source note: compiled from web-search snippets (July 2026), **not** full-text reads. Several
> entries are very recent preprints — read the top 2-3 in full before citing as precedent. arXiv IDs
> from search may be approximate.

## Verdict (one line)
The **components are well-trodden** (reward-variance→gradient; variance-as-learnability for data
selection; pass@k elicitation). What we did **not** find is a paper with our exact headline — *use
within-group reward variance / pass@k measured on the SFT checkpoint to decide when to stop SFT, and
note that SFT-accuracy / loss / termination fail as signals, across two domains.* So our result is
best positioned as a **novel synthesis / repurposing** of established quantities (reward variance as a
*checkpoint-readiness* signal rather than a per-prompt data-selection signal), landing in a live
research conversation.

## 1. "Reward variance = the gradient" is textbook GRPO
Zero-variance groups (all rollouts get the same reward, acc = 0 or 1) → zero normalized advantage →
**zero gradient**. This is exactly the failure mode **DAPO's dynamic sampling** is built to avoid
(oversample, filter out prompts with accuracy 0 or 1, keep only groups with reward spread). So "the
within-group reward std is what RL can act on" is standard. Our contribution is applying the same
quantity at the **checkpoint** level (is this SFT dose RL-ready?) rather than the per-prompt level.
- From GRPO to DAPO and GSPO — https://huggingface.co/blog/NormalUhr/grpo-to-dapo-and-gspo
- GRPO, Dr. GRPO, and DAPO Are Three Operations on One Number — https://arxiv.org/pdf/2607.00152
- Gradient Starvation in Binary-Reward GRPO — https://arxiv.org/html/2605.07689

## 2. Reward variance as a learnability / data-selection signal (active line)
Recent RLVR work uses per-prompt reward variance (or the Bernoulli p(1−p)) to select/weight training
prompts. Notably one result shows **p(1−p) lower-bounds the KL between the initial and optimal
model**, i.e. it quantifies a sample's gradient informativeness — nearly identical to our mechanism.
Distinction: these use variance to choose *which prompts to train on*; we use it to decide *when the
SFT checkpoint is RL-ready*. Same statistic, different decision.
- VADE: Variance-Aware Dynamic Sampling for Multimodal RL — https://arxiv.org/html/2511.18902
- Reinforce-Ada: Adaptive Sampling under Non-linear RL Objectives — https://arxiv.org/pdf/2510.04996
- LearnAlign: Data Selection for LLM RL via Gradient Alignment — https://arxiv.org/pdf/2506.11480

## 3. The pass@k / "elicitation" basis (our pass@16 predictor)
RLVR raises pass@1 but not pass@k at large k — the correct reasoning paths are *already in the base*,
and RL sharpens sampling toward them. This is the theory behind "post-SFT pass@k predicts post-RL
pass@1," and why a high pass@16 at math-p00 implies RL-from-base is already near the ceiling.
- Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? (Yue et al., 2025) —
  https://openreview.net/forum?id=4OsgYD7em5
- RLVR Implicitly Incentivizes Correct Reasoning in Base LLMs — https://arxiv.org/html/2506.14245v2

## 4. Closest to our actual question — when to stop SFT before RL
Directly argues the SFT amount that maximizes supervised metrics ≠ the amount best for RL, and that
**stopping SFT early to preserve generation diversity / plasticity improves RL** — essentially our
conclusion (don't over-SFT; the RL-relevant quantity isn't SFT accuracy). Complementary work on
over-training / diversity collapse is in the same space.
- When RL Fails after SFT: Rejuvenating Model Plasticity for Robust SFT-to-RL Handoff —
  https://arxiv.org/pdf/2606.09932
- Understanding Diversity Collapse in RLVR via Overtraining — https://arxiv.org/pdf/2606.15455
- Supervised Fine-Tuning versus Reinforcement Learning: A Study of Post-Training Methods —
  https://arxiv.org/html/2603.13985v1

## 5. Does anyone maximize reward variance *before* RL? (the "shape SFT for the RL signal" question)
Distinct question from §2 (which selects *RL* prompts by variance): is there work that treats the
resulting within-group reward variance as the **objective/selection criterion of the pre-RL / SFT
stage**? Verdict from a web-snippet sweep (July 2026, **not** full-text reads): **no paper directly
optimizes reward variance as the SFT-stage target.** The quantity is only ever manipulated *during*
RL, and the pre-RL work that exists targets a **proxy — entropy/diversity — not the reward-projected
variance.** This is exactly our wedge (and the wedge vs Kang et al. "Quagmires", §6): everyone uses
coverage/entropy proxies; the reward-projected second moment is the untargeted quantity.

- **Closest existing line — diversity/entropy-preserving SFT** (the real competitor to any "reward-
  variance-maximizing SFT" contribution we might claim). Modifies the *SFT objective* to preserve
  output diversity so downstream RL has more to explore, but optimizes **entropy**, not reward
  variance — a necessary-but-not-sufficient proxy (diversity only becomes signal when it lands on both
  sides of the reward boundary):
  - Preserving Diversity in Supervised Fine-Tuning of LLMs (GEM; reverse-KL + entropy SFT objective) —
    https://arxiv.org/html/2408.16673
  - SED-SFT: Selectively Encouraging Diversity in Supervised Fine-Tuning — https://arxiv.org/pdf/2602.07464
  - Entropy-Preserving SFT via Adaptive Self-Distillation — https://arxiv.org/html/2602.02244
- **Variance manipulated, but at RL time (not before):**
  - RC-GRPO: reward-conditioned rollouts that *inject* within-group variance when the SFT policy has
    collapsed — https://arxiv.org/html/2602.03025
  - (plus DAPO dynamic sampling / VADE / Reinforce-Ada from §2 — all RL-time prompt selection.)
- **pass@k / diversity as an RL objective (not SFT):**
  - Pass@K Policy Optimization — https://arxiv.org/html/2505.15201v2
  - Polychromic Objectives for Reinforcement Learning — https://arxiv.org/pdf/2509.25424

**The gap:** nobody treats within-group reward variance as the objective/selection criterion for the
SFT corpus (either an SFT loss term or choosing SFT data that maximizes the downstream checkpoint's
reward variance). Our "option C" — SFT on data designed to maximize reward variance, measured against
post-RL — appears genuinely open. **Differentiation required:** the competitor to beat is entropy-
preserving SFT above; the testable claim is that targeting the reward-projected variance directly beats
targeting raw entropy (SFT-with-entropy-objective vs SFT-data-chosen-for-reward-variance, both scored
by post-RL). **Caveat:** snippet-level sweep only — read the three §5 entropy-SFT entries in full
before claiming novelty (a recent preprint could close the gap).

## 6. Concurrent — the paper that most overlaps our exact question (READ IN FULL)
**Quagmires in SFT-RL Post-Training: When High SFT Scores Mislead and What to Use Instead** (Kang et
al., Meta FAIR + Virginia Tech, Oct 2025) — https://arxiv.org/pdf/2510.01624. Same research question,
at a scale we can't match (>1M A100 hrs; Llama3-8B / Mistral-Nemo-12B / **Qwen3-4B-base**; SFT on
Llama-Nemotron & AceReasoner1.1; RL on MATH & **DeepScaleR** via **GRPO** — our exact policy/RL stack).
- **Their headline = ours:** high post-SFT accuracy does *not* predict post-RL; sometimes RL-from-base
  beats RL-from-SFT. Their Qwen3-4B-base case: post-SFT uncorrelated with post-RL, post-RL flat — the
  same "RL substitutes for SFT" we see; they **defer it to the appendix as qualitative** (can't fit a
  predictor to a flat target).
- **Their two proposed predictors:** (1) generalization/validation loss on held-out reasoning (flares
  up with over-training, predicts RL gains); (2) **Pass@large k** (Pass@64 over 256 reps) — their most
  robust predictor. Baseline they beat: post-SFT Pass@1. Metrics: R², Spearman. Math only.
- **What they do NOT do (our gaps):** (a) within-group reward *variance* — the actual GRPO advantage
  denominator — as distinct from Pass@k coverage (our divergence analysis: on **held-out** targets
  reward_std beats Pass@16, pooled +0.82 vs +0.58; Pass@k only ties on in-dist reward; mechanism =
  Pass@k credits the growing saturated tail that gives ~0 gradient, math 0→20% / IF 19→38% of covered
  prompts); (b) any **non-math** domain (their stated #1 limitation — we have instruction-following);
  (c) center the **flat-post-RL regime** they sideline, explained by base reward variance; (d) a
  **continuous token-dose** stop rule vs their discrete recipe ranking; (e) **cheaper** signal (n=16 vs
  Pass@64/256-reps — and Pass@k saturates *more* at larger k, so our critique strengthens at their k).
- **Reconciliation trap (§3.1):** they find val loss *works*; our §E finds val loss ~0/uninformative.
  Not a contradiction — their gen-loss only becomes predictive in the **over-training** regime where it
  flares up; our LoRA single-epoch token-interval runs never reach that flare, so loss stays flat while
  reward variance is informative throughout. Frame as a sub-result, not a conflict.

## How to position our result (for a writeup)
- **Not novel (do not re-fight):** reward-variance→gradient (DAPO); reward-variance-as-learnability for
  RL-time data selection (§2); pass@k elicitation (Yue et al.); **"high SFT scores mislead" + Pass@large
  k as a post-SFT predictor (Kang et al. "Quagmires", §6)** — Meta already owns these at 1M-GPU-hr scale.
- **Our angle (the wedge vs §6):** (a) within-group reward **variance** — the actual GRPO advantage
  denominator — as a *finer, cheaper* predictor than Pass@k coverage: on **held-out** targets reward_std
  beats Pass@16 (pooled +0.82 vs +0.58), and Pass@k only ties on in-dist reward; mechanism = Pass@k gives
  full credit to a saturated tail that supplies ~0 gradient (math 0→20% / IF 19→38% of covered prompts).
  (b) reward variance as a *checkpoint-level stop-SFT readiness* signal, not a per-prompt selector.
  (c) the explicit *negative* result that intuitive stop signals fail cross-domain — SFT-only accuracy
  (+0.93 IF but +0.03 math), val loss (~0 in the under-trained regime; reconcile w/ §6's over-trained
  gen-loss), termination (−0.12). (d) **cross-domain** validation (instruction-following + math) — §6 is
  math-only, their stated #1 limitation. (e) the base model's reward variance predicts *whether SFT helps
  RL at all* (explains §6's sidelined flat-Qwen3 case).
- **Honest scope:** small n (6–9 doses/case), single-RL-seed on math; lead with per-case direction +
  pooled rank, not p-values.
- **Next:** read the §5 entropy-SFT trio + §6 Quagmires (esp. appendix Qwen3 numbers) in full before
  claiming novelty; a third domain where the base is weak (e.g. K&K logic) + more RL seeds firms up the
  calibration; optionally the "option C" interventional pilot (§5) as a second contribution.
