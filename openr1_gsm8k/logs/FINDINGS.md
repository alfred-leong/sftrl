# sft2rl-transition-signal — Consolidated Findings

_Single source of truth for results to date. Consolidated 2026-07-19, extended 2026-07-21;
supersedes all prior per-run logs in this directory (deleted). Live run-state also mirrored in
`~/.claude/.../memory/`._

**Two studies, read them separately:**
- **Study A** (§1–§4) — Qwen3-4B *instruct* + Tulu mixture. Result: SFT and RL act as
  **substitutes**; the SFT axis collapses to two flat levels.
- **Study B** (below §4) — Qwen3-4B-**Base** + balance-budget paper datasets. Result: a genuine
  **phase transition at ~p40**, predictable from a static probe, plus a **scissor** where
  SFT-only accuracy declines while RL headroom grows. Study B is the cleaner instantiation
  (no prior instruction tuning to confound the dose axis) and is the current line of work.

## 1. Study
How does the **amount of upstream SFT** change what subsequent **online RL (GRPO)** can
recover? Axis = SFT "dose": `p00` = base model (no SFT), `p50` = SFT checkpoint at ~50% of
one epoch (ckpt-3128), `p100` = fully SFT'd (checkpoint-final). Each point is then RL-trained
with an identical GRPO config and evaluated by (a) held-out **eval_reward** (per source) and
(b) downstream **lm-eval** benchmarks.

- **Model:** Qwen3-4B (dense, instruct/post-trained) — primary. Qwen3.5-4B (hybrid linear-attn,
  multimodal base) — SFT completed, RL blocked by a vLLM weight-sync issue (documented).
- **SFT data:** filtered Tulu-3 mixture, 15 sources, ~810k examples, 1 epoch, 626M tokens.
- **RL data:** GRPO on code + math (DAPO-17k, DeepScaleR) + IFEval; verifiable rewards routed
  by source. ~60k train prompts; val 200/source (25% ifeval).
- **GRPO config (v2, final):** LoRA fresh, beta=0 (no ref), lr 1e-5, group 8, 4 prompts/step,
  4000 steps, completion cap 2048, thinking OFF, vLLM colocate. ~10-13 s/step, ~14-18 h/run.

## 2. Headline results

**SFT damages reward-task ability; RL restores it from any dose; endpoints converge.**
SFT and RL behave as **substitutes** on this axis.

### 2a. eval_reward (RL held-out reward), step-0 (no RL) → final (@4000)
| point | step-0 (no RL) | final @4000 | RL gain |
|---|---|---|---|
| p00 (base)     | **0.506** | 0.546 | +0.040 |
| p50 (50% SFT)  | **0.253** | 0.512 | +0.259 |
| p100 (full SFT)| **0.256** | 0.538 | +0.282 |

- **1-epoch LoRA Tulu SFT ~HALVES resting reward-task performance** (0.506 → ~0.253), and the
  damage is **essentially complete by 50% of the epoch** (p50 ≈ p100, differ 0.003). Verified
  p50/p100 are genuinely different weights — real saturation, not a merge bug.
- **RL recovers it almost fully regardless of SFT dose**; all three endpoints converge to
  ~0.51–0.55. SFT'd models start lower/terser/higher-entropy and RL climbs ~7× faster from there.
- p50 and p100 track the **same recovery curve** (within ~0.02 at every eval, overlapping by
  step 1500); p00 rides a visibly higher curve throughout. No mid-path dip → path is monotone.
- **Conclusion: the SFT axis is TWO LEVELS, not a gradient** — base (~0.51 at rest) vs any-SFT
  (~0.25 at rest). All structure is compressed into **p10–p40**; p60–p90 would just retrace
  p50/p100 (not worth running). Mapping p10–p40 is the one open sweep that would add signal.

### 2b. Downstream lm-eval (6-model matrix, thinking OFF; ±stderr where shown)
| task | base | p50-SFT | p100-SFT | p00-RL | p50-RL | p100-RL |
|---|---|---|---|---|---|---|
| gsm8k (flex)              | .842 | .801 | .800 | .851 | .899 | .886 | (±~.010)
| humaneval_instruct pass@1 | .829 | .695 | .701 | .878 | .835 | .829 | (±~.03, n=164)
| ifeval inst_strict        | .850 | .778 | .794 | .873 | .827 | .830 | (in-distribution)
| truthfulqa_mc2 acc        | .517 | .529 | .524 | .522 | .569 | .574 | (±~.016)

- Corroborates the reward-side story on independent held-out benchmarks. **SFT degrades**
  (gsm8k −.04, humaneval −.13, ifeval −.07; truthfulqa flat) and **saturates by 50%**
  (p50 ≈ p100 everywhere). Milder than the reward halving because gsm8k/humaneval are easier
  than the competition-math/code reward set.
- **RL reverses it from every start**; all RL endpoints land in a tight band **at/above base**.
  RL even EXCEEDS base on gsm8k & truthfulqa (math-heavy RL signal adds capability).
- Mild interaction: p00-RL best on code/ifeval; p50/p100-RL best on gsm8k/truthfulqa — within ~.05.
- CAVEATS: single seed/run point estimates (intra-stage p50-vs-p100 diffs are noise); IFEval is
  in-distribution (RL trained on its train split) so its RL numbers are generous.

### 2c. Thinking-ON diagnostic (base / p100-SFT / p100-RL; gsm8k)
- gsm8k flexible off→on: base .842→.884 (+.042), p100-SFT .800→.844 (+.044), p100-RL .886→.889 (+.003).
- **The SFT model DOES reason when prompted** (+.044) → SFT did not destroy reasoning capability,
  only shifted the DEFAULT mode. Thinking-on lifts base and SFT ~equally, so the ~.04 gsm8k gap
  **persists in both modes** → the math degradation is a genuine (small, mode-independent)
  capability regression, NOT a reasoning-off artifact. A reasoning-preserving re-SFT likely
  won't fix it. (humaneval thinking-on discarded — harness artifact, all models crater.)

## 3. SFT phase (completed, both models)
- Qwen3.5-4B: 3 seeds, full epoch, final overall val loss 0.619–0.624 (tight band).
- Qwen3-4B: 3 seeds, full epoch, final overall val loss 0.6695–0.6717 (not comparable to
  Qwen3.5 — different tokenizer/vocab). All adapters load + forward OK (GRPO-ready).
- SFT config: LoRA r16/α32/drop0.01 on 7 dense proj, lr 5e-6 cosine, eff batch 128, 1 epoch,
  completion-only loss, max_seq 8192, 10M-token checkpoints. 4-GPU DDP on GPUs 4-7.

## 4. Key gotchas (carry forward — these cost the most time)
- **THINKING-MODE CONFOUND (v1's fatal flaw):** Qwen3 chat template injects the empty
  `<think>\n\n</think>` block ONLY when `enable_thinking=False`; undefined ⇒ thinking ON ⇒ base
  model reasons past the cap, never answers. v1's "SFT gives +reward" headline was this artifact.
  FIX: `chat_template_kwargs={enable_thinking: false}` for ALL runs (train, eval, prompt filter).
- **GRPO WASN'T LEARNING in v1:** lr 1e-6 × 4 prompts/step × 400 steps = 0.027 epoch, half the
  groups zero-gradient ⇒ flat reward. v2 fixed with lr 1e-5, 4000 steps, cap 2048.
- **GENERATION-BATCH TOKEN CEILING ~98k–131k:** tokens = completions × (max_prompt + cap).
  Above the ceiling a step NEVER completes (100% util, no OOM, no traceback). **Step 1 always
  succeeds; the stall hits step 2+ — a 1-step smoke proves nothing; use ≥8-step smokes.** Stay
  ≤ 32 completions/step (= 98k at cap 2048). base.yaml default `gradient_accumulation_steps: 4`
  silently inflates to 128 comp/step → set ga=1 explicitly in every RL config.
- **Orphaned procs:** between RL runs reap BOTH `sft2rl.rl.train_grpo` AND `EngineCore|vllm`;
  verify nvidia-smi shows GPUs 4-7 at 0 MiB before relaunch.
- **Long-prompt filter:** `apply_chat_template(tokenize=True)` returns a `BatchEncoding` (Mapping,
  NOT a dict subclass) — key off `list` for the plain-token-ids case, else the filter no-ops and
  a long prompt aborts the DDP run at vLLM. `_filter_long_prompts` drops prompts > max_prompt_tokens.
- **Broken HF token → 401 on PUBLIC datasets:** force anonymous (HF_TOKEN_PATH → empty file,
  unset HF_TOKEN) in run_lm_eval.sh; do NOT touch the user's real token file.
- **Detach long runs** via `setsid nohup` (PPID=1) — harness background tasks get SIGTERM'd on
  session stop.
- **Qwen3.5 vLLM colocate BLOCKED:** multimodal-vs-text arch weight-name mismatch + fused
  linear-attn proj; use HF generate (too slow for full epoch). Dense Qwen3-4B has no such issue.

---

# STUDY B — Qwen3-4B-**Base** + balance-budget paper datasets (2026-07-19 → 07-21)

Separate, cleaner instantiation of the same question. Study A above used an already
post-trained Qwen3-4B + Tulu mixture; Study B starts from a **pretraining-only base model**
so the SFT dose axis is not confounded by prior instruction tuning, and uses the datasets /
LoRA / SFT hyperparameters from *Balancing the Budget* (arXiv 2502.11284), with **GRPO**
substituted for the paper's DPO.

## B1. Setup
- **Model:** `Qwen/Qwen3-4B-Base` (dense, 36L, pretraining-only, no chat template).
  Paper ChatML template attached by us; EOS retargeted to `<|im_end|>` (151645).
- **SFT data:** paper's math (`gsm8k-gpt4ogenerations`, expanded per correct solution) +
  instruction-following (`tulu-3-sft-personas-instruction-following`). ~64.5M train tokens
  over 2 epochs. Completion-only masking (our practice; paper used full-text).
- **SFT config (paper):** LoRA r32/α32/dropout 0 on 7 proj; lr 5e-5 cosine, warmup 0.1,
  wd 0.01, adamw_8bit, eff batch 16, 2 epochs, max_seq 1024, gradient_checkpointing OFF.
  Final val loss: math 0.214 / instruction 0.938 / overall 0.533.
- **Dose axis:** checkpoints every 3.2M tokens (21 total); each **decile p00…p100** mapped to
  the checkpoint nearest that fraction of total tokens_seen. p00 = raw base (no adapter).
- **GRPO (ours):** 2000 steps, LoRA r32, **constant lr 1e-5** (`constant_with_warmup`,
  warmup_ratio 0 ⇒ genuinely flat, verified), group 8, ≤32 completions/step, max_completion
  1024, max_prompt 512, beta 0, vLLM colocate. Sources: `math_gsm8k` + `ifeval`
  (ifeval upsampled to 1k train prompts). Reward = paper prompts, our verifiable reward.
- **RL runs completed at:** p00, p10, p20, p40, p50, p60, p80, p100. (p30/p70/p90 not run.)

## B2. Headline: the SFT→RL transition has a PHASE TRANSITION at ~p40

Unlike Study A (two flat levels), Study B resolves a **sharp step** in the dose axis, and it
is **predictable from a static, single-checkpoint measurement**.

### B2a. Static post-SFT "learnability probe" (no RL required)
16 samples/prompt × 200 held-out IFEval prompts, temp 1.0, scored with the *same* vendored
IFEval verifier the GRPO reward uses. (`scripts/probe_learnability.py`, `run_probe_sweep.sh`.)

| dose | mean_follow | pass_rate | learnable_band | grad_avail | reward_std | terminated |
|---|---|---|---|---|---|---|
| p00 | 0.352 | 0.238 | 0.540 | 0.775 | 0.236 | **0.000** |
| p10 | 0.502 | 0.386 | 0.505 | 0.640 | 0.185 | 0.033 |
| p20 | 0.502 | 0.380 | 0.530 | 0.635 | 0.177 | 0.015 |
| p30 | 0.490 | 0.373 | 0.485 | 0.630 | 0.183 | **0.001** |
| **p40** | 0.558 | 0.435 | 0.600 | 0.710 | 0.213 | **0.193** |
| p50 | 0.566 | 0.450 | 0.585 | 0.700 | 0.215 | 0.207 |
| p60 | 0.560 | 0.444 | 0.560 | 0.675 | 0.210 | 0.134 |
| p70 | 0.565 | 0.448 | 0.565 | 0.690 | 0.210 | 0.196 |
| p80 | 0.568 | 0.449 | 0.570 | 0.675 | 0.204 | 0.190 |
| p90 | 0.576 | 0.459 | 0.580 | 0.680 | 0.210 | 0.192 |
| p100| 0.574 | 0.458 | 0.560 | 0.680 | 0.205 | 0.193 |

- **`terminated` is a STEP, not a ramp:** ~0 through p30, switches on at p40, then holds.
  The model learns to emit `<|im_end|>` between 30% and 40% of SFT. Quality metrics pivot at
  the same point (mean_follow 0.49 → 0.56). Mild *trough* at p30 (a "half-formatted" regime
  briefly worse than p20).
- **Everything saturates by p40.** p40→p100 differences are inside n=200 noise on every metric.
- Sanity: probe pass_rate at p50 (0.450) ≈ lm-eval SFT strict-acc (0.473). Verifier is faithful.

### B2b. RL outcome — steps at the SAME p40 boundary (held-out RL eval_reward)
| dose | eval_reward | ifeval | math_gsm8k | clip | term_len | entropy | logp_diff |
|---|---|---|---|---|---|---|---|
| p00 | 0.6511 | 0.6212 | 0.6680 | 1.000 | 0.0 | 1.02 | .02481 |
| p10 | 0.7478 | 0.7335 | 0.7559 | 0.770 | 558.6 | 5.78 | .01524 |
| p20 | 0.7499 | 0.7376 | 0.7568 | 0.777 | 528.1 | 5.41 | .01295 |
| **p40** | **0.7726** | 0.7645 | 0.7772 | 0.736 | 547.9 | 5.91 | .01081 |
| p50 | 0.7741 | 0.7584 | 0.7829 | 0.748 | 535.3 | 5.71 | .01217 |
| p60 | 0.7790 | 0.7703 | 0.7839 | 0.851 | 446.7 | 3.20 | .01208 |
| p80 | 0.7830 | 0.7841 | 0.7824 | 0.777 | 517.2 | 4.86 | .01357 |
| p100| 0.7777 | 0.7627 | 0.7861 | 0.733 | 550.7 | 5.86 | .00945 |

- **Two plateaus with a step:** p10/p20 ≈ 0.749; p40–p100 ≈ 0.773–0.783. The **+0.023 jump
  lands exactly at p30→p40**, where the static probe said termination switches on, while
  within-plateau variation is only ~0.005.
- **⇒ A cheap static single-checkpoint probe PREDICTED where the RL outcome would step.**
- p00 is degenerate: earns reward 0.651 *without ever terminating* (`clipped_ratio` 1.0,
  entropy 1.02) — it rambles to the 1024 cap and happens to contain `#### answer`. The reward
  has no termination penalty, so p00's number is not comparable to the rest.
- **Outlier:** p60 converged to an unusually low-entropy policy (3.20 vs ~5.7 typical,
  clip 0.851, shorter completions). Reward in line with neighbours; dynamics anomalous.

### B2c. Downstream lm-eval — the "scissor"
IFEval prompt-level strict-acc and gsm8k exact-match (greedy).

| dose | SFT gsm8k | RL gsm8k | SFT ifeval | RL ifeval | RL gain (IF) |
|---|---|---|---|---|---|
| p00 | .8476 | .8605 | .2828 | .3346 | +.0518 |
| p20 | .8863 | .9037 | .4843 | .5213 | +.0370 |
| p40 | .8916 | .9075 | .4732 | .5545 | +.0813 |
| p50 | .8939 | .9121 | .4732 | .5250 | +.0518 |
| p60 | .8931 | .9045 | .4713 | .5508 | +.0795 |
| p80 | .9014 | .9105 | **.4455** | .5471 | +.1017 |
| p100| .8939 | .9075 | .4566 | **.5786** | **+.1220** |

- **THE SCISSOR (main new result):** across the upper plateau the two curves move in
  **opposite directions** — SFT-only drifts DOWN (p20 .484 → p80 .446) while post-RL drifts
  UP (.521 → .547, peak .579 at p100). RL gain therefore climbs **+3.7 pts (p20) → +12.2 pts
  (p100)**.
- ⇒ **More SFT past the plateau looks useless — even mildly harmful — if you only measure the
  SFT checkpoint, yet it is exactly what buys the RL headroom.**
- **Math is dose-insensitive** (SFT .886–.901, RL .904–.912 across all doses). The entire
  effect is instruction-following. (gsm8k saturates almost immediately after p00.)

## B3. Answer to the research question (two-part)
1. **Coarse — "has SFT done enough for RL to engage?" → YES, cheaply detectable.**
   The **termination phase transition** (~p40 here) is visible in one static checkpoint and the
   RL reward steps at exactly that boundary. Below it the policy never emits EOS, vLLM samples
   are badly off-policy (imp-ratio ~0.55 vs ~0.9), and RL is crippled. **This is the usable
   stopping FLOOR.**
2. **Fine — "does more SFT past the plateau still help RL?" → YES (+5→12 pts), but NO static
   metric sees it.** Every probe metric (learnable_band, grad_avail, reward_std, cusp, and the
   full pass-rate band distribution) is flat across p40–p100, and early-RL scalars (first 10–50
   steps) are tied too. The headroom emerges only late in RL. **The ceiling cannot be
   shortcut — it must be paid for with an actual RL run.**

Negative result worth recording: **single-checkpoint sampling probes are ruled out** as a
predictor of the fine headroom. The p50→p100 policy-consistency gap (`logp_diff` .0122 →
.0094) *widens over training* rather than being present at the start.

## B4. Artifacts / code
- Charts + metric glossary: `logs/qb/learnability_probe.html`
  (artifact `https://claude.ai/code/artifact/f25a2de0-d6a9-48b2-ab8d-21eebc61be43`).
- Probe: `scripts/probe_learnability.py`, `scripts/run_probe_sweep.sh`.
  Raw JSON: `$ROOT/eval/qwen3base/learnability_probe/p*.json` (incl. per-prompt pass histograms).
- Pipeline: `scripts/run_qwen3base_pipeline.sh` (env `GRPO_LABELS` / `EVAL_LABELS` scope it).
- Configs: `configs/sft/qwen3base/*.yaml`, `configs/rl/qwen3base/{base,sweep}/*.yaml`.

## B5. Study-B gotchas (additions to §4)
- **vLLM reads EOS from the model dir at `model.name_or_path`** — trl's colocate SamplingParams
  sets NO `stop_token_ids`. Every policy dir must be ChatML+EOS-synced (tokenizer,
  `config.eos_token_id`, AND `generation_config.eos_token_id`) or base policies never terminate.
- **FlashInfer sampler JIT needs `ninja` on PATH.** The `ninja` binary ships in the conda env's
  `bin/` but that dir isn't on PATH by default → vLLM engine init dies with
  `FileNotFoundError: 'ninja'`. Fix: prepend `$CONDA_PREFIX/bin` to PATH.
- **`runner.log` is append-only across pipeline invocations** — a stale
  `"DECILE pipeline COMPLETE"` from a previous run will false-trigger any waiter that greps it.
  Key completion waiters off `final_metrics.json` files instead.
- Reward has **no termination penalty**, so an unterminated rambling policy (p00) can score
  respectably. Always read `clipped_ratio` / `mean_terminated_length` alongside `eval_reward`.

---

# STUDY C — instruction-following ONLY (in progress, started 2026-07-21)

Motivated by B2c: math was dose-insensitive (saturated at p00) and diluted the reward,
so the whole Study-B effect came from IF. Study C drops math entirely.

- **SFT:** `allenai/tulu-3-sft-personas-instruction-following` only.
- **RL train:** `allenai/RLVR-IFeval` (14,973 rows) — no upsampling needed (B used 541→1k tiling).
- **Eval:** `google/IFEval` (541) held out entirely. **Verified 0 exact prompt overlap** with
  RLVR-IFeval → fixes the in-distribution caveat that made Study A's IFEval RL numbers generous.
- **Design:** probe-first. Probe every SFT checkpoint (~3 min each) to locate the termination
  transition, THEN place GRPO runs adaptively to bracket it, instead of uniform deciles.

## C0. Reward integration (DONE)
`rewards/ifeval_rlvr_lib.py` (24 validators, faithful port of open-instruct
`if_functions.py`) + `rewards/ifeval_rlvr.py` (source `ifeval_rlvr`), registered in
`registry.py`. Tests: `tests/test_ifeval_rlvr.py` — 28 tests, pass+fail case per validator
plus a guard that all 24 are implemented AND tested. All pass.
Coverage verified: **0 unknown `func_name` across all 14,973 rows.**

**Reward is BINARY** (1 constraint/prompt), unlike Study B's fractional google-IFEval reward.
(For reference, google/IFEval itself is only semi-dense: 305/541 prompts have a single
instruction, 179 have 2, 57 have 3.)

### C0a. ⚠ The reward has a non-zero floor — degenerate policies score for free
| degenerate response | fraction of RLVR-IFeval constraints satisfied |
|---|---|
| **empty string** | **0.208** |
| generic one-liner | 0.087 |
| rambling filler | 0.127 |

An **empty response trivially satisfies 4 validators** — `validate_lowercase`,
`validate_uppercase`, `validate_no_commas`, `validate_forbidden_words` (all 1.000) — plus
partial credit on the count-based ones (`verify_sentence_constraint` .362,
`validate_frequency_capital_words` .340, `validate_word_constraint` .306).
This is the same hazard as Study B's p00 (scored 0.651 while never terminating): **read
`clipped_ratio` / `mean_terminated_length` alongside reward, and treat ~0.21 as the floor,
not 0.** Consider reporting reward normalized against this floor.

### C0b. Documented deviation from upstream — `validate_choice`
RLVR-IFeval stores `options` as a *string* ("a), b), c), d)"), but upstream annotates it as a
list and does `any(option in text for option in options)` — on a string that iterates
CHARACTERS, so it passes almost any text. Measured on generic filler text:

| implementation | validate_choice pass rate |
|---|---|
| upstream (chars) | **1.000** (615/615) — free reward on 4.1% of the dataset |
| ours (split on commas) | 0.000 (0/615) |

We split the string. Set `STRICT_UPSTREAM_CHOICE = True` in `ifeval_rlvr_lib.py` to
reproduce upstream exactly.

## C1. Phase 2 SFT (DONE)
23.34M train tokens over 2 epochs (Study B: 64.5M), 3,724 steps, ~21 min on GPUs 4-7.
**22 token-interval checkpoints** (interval 1.05M, set from the MEASURED corpus — Study B's
3.2M would have yielded only ~7 points). Final val loss **0.905** instruction
(vs 0.938 in Study B's mixture → instruction-only fits instruction slightly better).

## C2. Phase 3 probe — transition localized to **t045→t050** (DONE)
24 points (p00 + 22 checkpoints + final), 16 samples × 255 held-out RLVR prompts each,
binary rlvr verifier. Labels are ACTUAL token-% (`t045` = 45% of SFT tokens).
Prompts >512 tok are dropped (45/300) to mirror GRPO's `_filter_long_prompts`, so the
probe scores exactly the population RL trains on.

| pt | terminated | pass_rate | learnable | pt | terminated | pass_rate | learnable |
|---|---|---|---|---|---|---|---|
| p00 | 0.0005 | 0.190 | 0.471 | t054 | 0.1676 | 0.328 | 0.545 |
| t009 | 0.0039 | 0.266 | 0.502 | t059 | 0.1152 | 0.322 | 0.549 |
| t018 | 0.0154 | 0.274 | 0.533 | t063 | 0.1184 | 0.315 | 0.565 |
| t023 | 0.0147 | 0.286 | 0.545 | t068 | 0.1571 | 0.322 | 0.541 |
| t027 | 0.0466 | 0.287 | 0.541 | t072 | 0.1422 | 0.325 | 0.553 |
| t032 | 0.0963 | 0.298 | 0.526 | t077 | 0.1713 | 0.337 | 0.529 |
| t036 | 0.0466 | 0.290 | 0.549 | t085 | 0.1620 | 0.329 | 0.506 |
| t041 | 0.0299 | 0.314 | 0.518 | t090 | 0.1770 | 0.331 | 0.518 |
| t045 | 0.0373 | 0.294 | 0.537 | t095 | 0.1750 | 0.329 | 0.518 |
| **t050** | **0.1598** | 0.310 | 0.537 | p100 | 0.1792 | 0.332 | 0.537 |

- **Transition at t045→t050: +0.1225** (top jump; next largest is only +0.0498).
  Plateau means: **pre (t000–t045) 0.030 → post (t050–p100) 0.158**, a 5.3× step.
- **Cross-study consistency:** Study B's transition sat between p30–p40, Study C's at
  ~47% of tokens. Both land in the **40–50%-of-SFT** region despite different data,
  reward (fractional vs binary) and corpus size — evidence the transition is a property
  of *format acquisition*, not of a particular dataset.
- **Noisier than Study B:** a false-start bump at t032 (0.096) that falls back to 0.030
  at t041, and a dip at t059. Study B's step was monotone; this one oscillates.
- **`learnable_band` is FLAT (0.47–0.56) across the ENTIRE axis, including raw base.**
  It carries no dose information whatsoever — independently reproducing Study B's
  negative result on a different reward. Same for `mean_reward_std` (0.176–0.211).
- `pass_rate` climbs 0.190 → ~0.33 and saturates by ~t050, mirroring `terminated`.
- Binary scorer ⇒ `mean_follow == pass_rate` and `learnable_band == grad_available`
  identically (a useful self-check that the scorer is wired correctly).

### C2a. Ops lessons (cost real time — fix carried forward)
- **Probe context blowout:** ~15% of RLVR prompts exceed 512 tok (2% exceed 2048, which
  hard-fails vLLM at `max_model_len`). GRPO drops these silently at train time; the probe
  must apply the SAME filter or it dies on prompts RL would never see.
- **`apply_chat_template(tokenize=True)` returns a `BatchEncoding`** — `len()` gives the
  number of KEYS (2), not tokens. Already in §4; it bit again while measuring prompt
  lengths and nearly sent the diagnosis the wrong way. Tokenize the rendered string.
- **Never key a completion waiter off a log string.** `phase3.log`/`runner.log` are
  append-only across invocations, so a stale "COMPLETE" from a previous run fires the
  waiter early. This caused TWO probe sweeps to race for the GPUs. Key off output files.
- **vLLM restart race:** a fixed `sleep 6` between probes is not enough — the next engine
  can see `free 105/139 GiB < required 0.9*139` and abort. Gate on measured free memory
  (`<2 GiB across 3 consecutive checks`), not a sleep.

## C3. Phase 4 GRPO — the termination transition does **NOT** gate RL (DONE)
7 doses × 2000 steps, seed 1, `eval_reward` on 255 held-out RLVR prompts × 8 generations
(n=2040 ⇒ binomial SE ≈ 0.011). `probe_pass` is the *pre-RL* pass rate of the same
checkpoint from C2, so `RL − probe` is the RL gain on a like-for-like metric.

| dose | probe_term | probe_pass (SFT) | **RL eval_reward** | RL gain | clip |
|---|---|---|---|---|---|
| p00 | 0.0005 | 0.190 | 0.360 | +0.171 | 1.000 |
| t027 | 0.0466 | 0.287 | 0.484 | +0.197 | 0.875 |
| t045 | 0.0373 | 0.294 | **0.580** | **+0.286** | 0.971 |
| t050 | 0.1598 | 0.310 | 0.578 | +0.268 | 0.928 |
| t059 | 0.1152 | 0.322 | **0.603** | +0.280 | 0.989 |
| t077 | 0.1713 | 0.337 | 0.552 | +0.215 | 0.799 |
| p100 | 0.1792 | 0.332 | 0.555 | +0.223 | 0.852 |

Adjacent deltas in units of pooled SE:
`p00→t027 +8.1` · `t027→t045 +6.2` · **`t045→t050 −0.1`** · `t050→t059 +1.6` ·
`t059→t077 −3.3` · `t077→p100 +0.2`

- **The pre-registered critical test is a clean null.** t045 and t050 are adjacent
  checkpoints 5% of SFT tokens apart that straddle the termination phase transition
  (`terminated` 0.037→0.160, a 4.3× step). Their RL endpoints are **0.580 vs 0.578
  (−0.1 SE)**. The probe signal that C2 localized so sharply has **no predictive value
  for what RL reaches.** This kills the natural reading of C2 — that crossing the
  termination transition is what "unlocks" RL.
- **What DOES predict the RL endpoint is earlier and smoother.** The gain is concentrated
  entirely in p00→t045 (+0.124 then +0.096, both >6 SE), i.e. it is already spent
  *before* the termination transition fires. After t045 nothing is reliably gained.
- **⚠ The apparent inverted-U here is SEED NOISE — see C5.** This table is n=1/dose. The
  seed sweep (3 seeds at t045/t059/p100) shows the upper region is **flat** (means within
  0.007); t059's 0.603 was a lucky draw. So "RL gain peaks at t045 and declines" does **not**
  replicate — read the C3 upper-plateau numbers as flat. The contradiction with Study B's
  scissor is correspondingly weaker: C has a flat plateau, not a genuine downturn. (Original
  untested explanations for a *real* downturn, now moot: single-domain RL saturation; entropy
  loss on one narrow domain — t077 has the lowest clip ratio 0.799.)
- **⚠ Single seed — do not over-read the decline (RESOLVED by C5).** The `t059→t077 −3.3 SE`
  drop used a *binomial eval* SE that ignores GRPO run-to-run variance. C5 measured that
  variance directly and it is large (t059 SD 0.040). The honest statement is: **RL endpoint
  rises steeply to ~t045, then is flat across the upper axis.** This was the single highest-value
  follow-up.
- **Bottom line for the research question:** the cheap static probe *can* tell you when
  SFT has produced a usable RL starting point (the termination transition is real and
  sharply localized), but it **cannot tell you when to stop SFT** — it keeps moving after
  the RL endpoint has stopped responding. Both studies now agree on the negative half of
  the answer; they disagree on whether extra SFT past that point is neutral (C) or
  beneficial (B).

### C3a. Ops lesson — the run that died of a full disk
`t077` failed at step 628/2000 with **no traceback**: its log simply ended truncated
mid-JSON (`'clip_rati`). Root cause was the **root filesystem hitting 100%**, not
anything in the training code. Each vLLM engine writes a ~230 MB `torch.compile` cache
entry keyed on the model dir, so a 7-dose sweep quietly added ~25 GB
(`~/.cache/vllm/torch_compile_cache`, 109 entries) to a disk already at 98%.
Fix carried forward: `run_ifonly_phase4.sh` now calls `free_disk` before every run —
purges that cache (it regenerates, ~2 min of startup) and **aborts if <40 GB free**
rather than discovering the problem 70 minutes in. A truncated log with no exception
should be read as *disk or OOM-kill*, never as a model/code bug.

> Re-reading this file's own C2a lesson would have saved time twice more: I again keyed a
> completion waiter off a log string and matched the stale `t077 FAILED` from the previous
> attempt. **Key waiters off output files (`final_metrics.json`), never off log text.**

## C4. Phase 5 downstream lm-eval on **fully held-out google/IFEval** (DONE, 2026-07-23)
15 models (base + 7 SFT doses + 7 RL doses), lm-eval vLLM TP=4, thinking OFF, `--apply_chat_template`.
Metric = `inst_level_strict_acc` on google/IFEval (**0 prompt overlap with RLVR-IFeval training —
fully held out**, the same metric Study B's scissor was measured on). lm-eval did not emit an
ifeval stderr; SE below is a binomial approximation (~±0.013 at instruction level, ~±0.02 prompt
level). Runner: `scripts/run_ifonly_phase5.sh` (evals the pre-merged `merged/{ifonly,rl-ifonly}-*`
dirs in place, no merge step). Results under `$ROOT/eval/downstream-ifonly/`.

| dose | SFT-only | **RL endpoint** | RL gain | (compare: RLVR eval_reward) |
|---|---|---|---|---|
| p00 | 0.435 | 0.496 | +0.061 | 0.360 |
| t027 | 0.532 | 0.592 | +0.060 | 0.484 |
| t045 | 0.567 | 0.621 | +0.054 | 0.580 |
| t050 | 0.550 | 0.646 | +0.096 | 0.578 |
| **t059** | 0.583 | **0.688** | **+0.106** | **0.603** |
| t077 | 0.582 | 0.661 | +0.079 | 0.552 |
| p100 | 0.588 | 0.663 | +0.076 | 0.555 |

- **Held-out metric CORROBORATES the in-distribution one.** The RL endpoint on held-out IFEval
  peaks at **t059 (0.688)** — the *exact same dose* where the in-distribution `eval_reward` peaked
  (0.603, C3). Two independent metrics, same inverted-U, same peak location ⇒ the inverted-U is a
  real property of the RL endpoint, not an artifact of scoring on RLVR-IFeval's own validators.
- **The contradiction with Study B now holds on B's own ruler.** RL gain peaks mid-upper
  (t059 +0.106) and *declines* to p100 (+0.076) — not B's monotone scissor (+3.7 → +12.2, maxing
  at p100). This closes explanation (ii) from C3: the disagreement is **not** a cross-metric
  artifact. Measured on the same held-out IFEval, Study C genuinely shows an inverted-U where B
  showed a scissor. (Likely explanation (i): single-narrow-domain RL saturates where mixed-domain
  RL keeps finding headroom.)
- **Termination-transition critical test survives, slightly muddier than in C3.** rl-t045 0.621 vs
  rl-t050 0.646 = **+0.025 (~2 SE, favoring t050)** — not the clean −0.1 SE null `eval_reward` gave.
  But both sit well below the t059 peak and the RL endpoint climbs *through* the transition region,
  peaking *after* it. So the sharp static termination step at t045→t050 still corresponds to **no
  discontinuity** in the RL endpoint — the transition does not gate RL. (Caveat: sft-t050 dips to
  0.550, below sft-t045 0.567 — single-seed SFT noise that inflates the t050 gain.)
- **SFT-only rises monotonically and saturates** (0.435 → ~0.588, flattening by ~t059) — unlike
  Study B where SFT-only *declined* with dose. So Study C has neither blade of B's scissor:
  SFT-only goes up (not down) and RL gain is inverted-U (not growing).
- **Capability retention (off-distribution probes):** humaneval_instruct flat **0.80–0.84** and
  truthfulqa_mc2 flat **0.53–0.55** across the entire axis ⇒ instruction-only SFT+RL does not
  damage code or truthfulness. gsm8k is **uninterpretable here** (0.22–0.85, non-monotone) — a
  thinking-off CoT-extraction artifact on a base-derived model, not a capability signal; not used.
- **Base-row caveat:** the `base` row is raw Qwen3-4B-Base with its *native* Qwen template, so its
  absolute numbers (e.g. gsm8k 0.221) are not comparable to the ChatML axis; **sft-p00 is the
  honest 0-dose anchor** (same weights region, same ChatML template as the whole SFT/RL axis).
- **⚠ Still n=1 seed/dose — see C5, which overturns the peak.** C4's held-out numbers are all
  seed-1 checkpoints, the *same* runs C3 measured. The seed sweep (C5) shows seed-1 t059 was a
  lucky high draw, so this "corroboration" is not independent of C3 — both peaks trace to one run.

## C5. Seed sweep — a steep early climb saturating by ~t036, then a FLAT plateau; the inverted-U does NOT survive (DONE, 2026-07-26)
Multi-seed `eval_reward` across **7 doses, clean n=3** (seed 1 = C3/Phase 4; seeds 2–3 + the
t013/t036 doses added by `scripts/run_ifonly_seedsweep.sh`; t013-s1 & t036-s2 initially lost to a
crash/reap-collision with the concurrent math run, then backfilled 2026-07-27 — see [[math-study-state]]).

| dose | seed 1 | seed 2 | seed 3 | **mean** | SD | n |
|---|---|---|---|---|---|---|
| p00  | 0.360 | 0.323 | 0.355 | **0.346** | 0.020 | 3 |
| t013 | 0.481 | 0.498 | 0.437 | **0.472** | 0.032 | 3 |
| t027 | 0.484 | 0.518 | 0.520 | **0.507** | 0.020 | 3 |
| t036 | 0.554 | 0.544 | 0.553 | **0.550** | 0.005 | 3 |
| t045 | 0.580 | 0.547 | 0.537 | **0.555** | 0.023 | 3 |
| t059 | **0.603** | 0.527 | 0.542 | **0.557** | 0.040 | 3 |
| p100 | 0.555 | 0.548 | 0.547 | **0.550** | 0.004 | 3 |

- **Two clean regimes, sharpened by the finer resolution.** (i) **Steep seed-robust climb that
  SATURATES by ~t036:** means rise p00 0.346 → t013 0.472 → t027 0.507 → t036 0.550, every step
  dwarfing the ~0.02 seed SD. (ii) **Everything above t036 is FLAT:** t036/t045/t059/p100 means sit
  within **0.007** (0.550–0.557) — indistinguishable. The t059-vs-p100 gap collapses from the n=1
  **+0.048** (C3) to **+0.008** (0.32 SE). No peak. **The RL endpoint is fully bought by ~36% of
  SFT**, so the termination transition (t045→t050) sits ~10% of SFT AFTER RL saturated — concrete
  reinforcement that it cannot gate RL.
- **The "peak at t059" was a single lucky seed.** It rested entirely on seed 1's 0.603 draw;
  seeds 2 and 3 both landed ~0.53–0.54, on the plateau. t059's SD (0.040) is **9× p100's** (0.004)
  — t059 is not a peak, it is the *noisiest* dose, and seed 1 caught a high sample of that noise.
- **This retracts the C4 "corroboration."** Phase 5's held-out IFEval peak at t059 was scored on
  the same seed-1 checkpoints, so it inherited the same lucky draw rather than confirming it
  independently. A held-out re-eval across all three seeds would be needed to say anything about the
  held-out metric's dose-shape; the safe read now is **flat there too**.
- **Net revision to C3/C4.** The RL endpoint is **flat across the upper SFT axis (t045→p100) once
  GRPO run-to-run noise is accounted for.** The apparent inverted-U was seed noise. What *does*
  survive: (i) all real RL movement is spent *early* (p00→t045), (ii) the t045↔t050 termination
  transition does not gate RL, (iii) SFT-only rises and saturates. The **contradiction with Study
  B's scissor is weaker** than C4 claimed — C shows a flat upper plateau, not a genuine downturn;
  whether B's +12.2-pt climb is itself seed-robust is untested (all B points are n=1).
- Per-seed run dirs: `$ROOT/runs_rl/rl-ifonly-{p00,t027,t045,t059,p100}-s{2,3}/`; seed 1 in the
  un-suffixed dirs. Reward floor / `clipped_ratio` caveat from C3 still applies to every cell above
  — note p00 all 3 seeds have `clipped_ratio`≈1.0 / `term_len`≈0 (never terminates; reward is the
  validator floor on truncated text), so p00's ~0.35 is a floor, not a learned policy.

## D. Study D — math axis (NuminaMath-CoT SFT → DeepScaleR GRPO → held-out MATH-500) (DONE, 2026-07-26)
Same recipe as Study C on math. Qwen3-4B-Base → LoRA SFT on `AI-MO/NuminaMath-CoT` (boxed-only,
≤3200 char, 30k cap) → GRPO on `agentica-org/DeepScaleR-Preview-Dataset` (math-verify `\boxed{}`
reward) → eval on held-out `HuggingFaceH4/MATH-500` (3/500 overlap). Quintile spread p00…p100.
Runs: `runs-math/`, `merged/{math,rl-math}-*`, `runs_rl/rl-math-*`, `eval/downstream-math/`.

**Held-out MATH-500 `exact_match`** (raw base = **0.706**):

| dose | SFT-only | post-RL | RL gain |
|---|---|---|---|
| p00 | 0.690 | 0.756 | +0.066 |
| p20 | 0.708 | 0.758 | +0.050 |
| p40 | 0.666 | 0.746 | +0.080 |
| p60 | 0.636 | 0.754 | +0.118 |
| p80 | 0.688 | 0.714 | +0.026 |
| p100| 0.644 | 0.710 | +0.066 |

- **Mechanically like Study C:** RL lifts every dose to ~0.71–0.76 with no dose trend; SFT dose does
  not gate the RL endpoint. RL gain +0.03…+0.12, no monotone pattern. SFT-only flat-to-*declining*
  (0.69→0.64) — NuminaMath SFT doesn't help a base already strong at math, mildly overfits.
- **⚠ TWO CONFOUNDS make it a weak test** (unlike C, where base was ~0): (i) **base near-saturated**
  on MATH-500 (0.706) ⇒ little headroom, so "flat across dose" ≈ "nowhere to climb"; (ii) **in-dist
  DeepScaleR reward length-capped** — post-RL `eval_reward` flat 0.30–0.34 with **80–99% of rollouts
  clipped at 1024 tok** (competition solutions run longer ⇒ boxed answer cut off). A clean in-dist
  curve needs max_completion ≥2048 (cf `max-completion-length-tradeoff`).
- ⚠ `run_math_phase5.sh` summary.py aggregation bug printed all "—"; real numbers re-aggregated from
  `eval/downstream-math/<label>/**/results*.json`.

### D2. Re-eval on NON-saturated benchmarks — the real picture (DONE, 2026-07-27)
MATH-500 saturation motivated re-scoring the SAME 13 checkpoints on harder held-out math, via new
lm-eval tasks (`configs/lm_eval/tasks/{olympiadbench,amc23,math500_l5,aime2024,omnimath}_verify.yaml`
+ `hardmath_utils.py`, math-verify scorer, max_gen 2048). Base-anchor (sft-p00) screen picked the
non-saturated ones: **OlympiadBench 0.23 · AMC-23 0.19 · MATH-500-L5 0.19** (vs full MATH-500 0.69);
aime2024 (0.07) & omnimath (0.05) dropped as near-floor. Results `eval/downstream-math-hard/`.

**OlympiadBench (n=674)** SFT-only → post-RL by dose: p00 .197→**.418** · p20 .362→.441 ·
p40 .347→.396 · p60 .328→.387 · p80 .359→.377 · p100 .341→.386 (raw base .226). AMC-23 & L5 same shape.

- **RL SUBSTITUTES FOR SFT (not complementary).** Three robust patterns across all 3 benchmarks:
  (i) RL from the un-SFT'd base gives a big jump (+.22 OlympiadBench / +.28 AMC / +.31 L5 → ~.42-.51);
  (ii) after SFT, RL adds almost nothing and the post-RL endpoint is FLAT-to-declining across dose
  (OlympiadBench .44→.39; p00/p20 best); (iii) RL-from-base ≥ RL-from-any-SFT-dose, and the RL
  endpoint (~.40) always beats SFT-only's plateau (~.35).
- So on non-saturated math, **the SFT dose does not gate the RL endpoint and SFT is redundant** — RL
  from base reaches the ceiling. Same verdict as Study C, now a GENUINE corroboration (not the §D1
  ceiling artifact). Upgrades Study D from "weak/confounded" to a real result.
- ⚠ **1 RL seed/dose** — **now superseded by §D4 (3 seeds/dose)**: RL≫SFT and "p00 best" survive;
  the smooth `.44→.39` decline does NOT (it is p00/p20 high, p40–p100 flat). ⚠ some contamination
  risk (OlympiadBench/AMC share sources with DeepScaleR training); AIME-2024 is the only fully
  post-cutoff set but floors at n=30.
- In the artifact **Study D** tab: §D1 (MATH-500 saturated) → §D2 (harder benchmarks, headline) →
  §D3 (in-dist length-cap caveat) → §D4 (seed sweep).

### D4. Math seed sweep — n=3 at all 6 doses; "p00 best" survives, the ordering below it does not (DONE, 2026-07-29)
12 new GRPO runs (seeds 2 & 3 × 6 doses) on two 2-GPU lanes, then the identical hard-math re-score.
Scripts: `scripts/run_math_seedsweep.sh` (per-lane `GPUS/TAG/MAIN_PORT/JOBS`, owner+GPU-scoped reap),
`scripts/run_math_seedsweep_eval.sh`, `scripts/run_math_seedsweep_eval_watch.sh` (wait-then-eval),
aggregator `scripts/analyze_math_seedsweep.py` → `eval/math/seedsweep/summary.{txt,json}`.
~6 h/run, ~13 h/lane-triple, all 12 done in ~37 h wall-clock.

**Composite (mean of OlympiadBench/AMC-23/MATH-500-L5 per run), 3-seed mean ± SD:**
p00 **.470 ± .004** · p20 .457 ± .008 · p40 .418 ± .015 · p60 .424 ± .028 · p80 .420 ± .022 ·
p100 .432 ± .036. Welch t vs p00: p20 2.4 · p40 **5.7** · p60 **2.8** · p80 **3.8** · p100 1.8.

- **p00 (no SFT) is the best dose, and now with error bars.** p00 is higher than the dose in
  **15/15** dose × benchmark comparisons. Significant vs the mid doses (p40/p60/p80); vs p20 and p100
  it is a consistent lean, not a proven gap. So "RL substitutes for SFT" is seed-robust.
- **The seed-1 fine structure was noise.** Seed 1 had p20 BEATING p00 on OlympiadBench (.441 vs .418);
  neither replication reproduced it, and p20's own seed SD (.019) swamps the .004 p00–p20 gap. §D2's
  tidy monotone decline is really **p00/p20 high, p40–p100 flat and low**.
- **Un-SFT'd is also the most reproducible dose:** p00's composite SD (.004) is **3–8× tighter** than
  every SFT dose (.008–.036). SFT adds run-to-run variance on top of costing accuracy. Variance is
  strongly dose-dependent, so single-seed cross-dose comparisons are not merely noisy — unequally so.
- **In-dist `eval_reward` is flat across all 6 doses at n=3** (.304–.323, overlapping SDs, no
  significant pair) — consistent with §D3's 1024-clip explanation; it carries no dose signal.
- **Batch confound checked and CLEARED.** Seed 1 was not batch-uniform (p00/p40/p80 at 24
  completions/step, p20/p60/p100 at 32); seeds 2–3 are uniform 24. Dropping seed 1 entirely leaves
  every p00-minus-dose gap within .007 (p20 −.020, p40 −.055, p60 −.040, p80 −.056, p100 −.029).
- Per-benchmark 3-seed means: OlympiadBench p00 .422±.006, p20 .418±.019, p40 .380±.019, p60 .394±.021,
  p80 .385±.011, p100 .400±.012 · AMC-23 .466±.007 / .450±.037 / .410±.042 / .406±.035 / .390±.018 /
  .450±.074 · MATH-500-L5 .522±.020 / .503±.041 / .463±.008 / .473±.031 / .485±.059 / .445±.041.
  **MATH-500-L5 and AMC-23 are much noisier than OlympiadBench** (small n) — prefer the composite.

## E. Which post-SFT metric predicts the post-RL endpoint? ("when to stop SFT") (DONE, 2026-07-27)
Assembled a panel of candidate POST-SFT predictors vs POST-RL targets across the IF axis (9 doses)
and math axis (6 doses), for two targets each (held-out downstream + in-dist reward). Ran the
learnability probe on the 6 math SFT checkpoints (`scripts/run_math_probe.sh` → `eval/math/
learnability_probe/`; probe extended with a `--scorer math` branch reusing `math_reward._score_one`).
Analysis: `scripts/analyze_stop_signal.py` (Spearman/Pearson per-case + pooled, target normalized to
per-case max; panel saved `eval/stop-signal/{panel.csv,report.json}`).

**⚠ REVISED 2026-07-29 after the math seed sweep (§D4).** These correlations originally used ONE RL
seed per math dose; both cases are now 3-seed means (`analyze_stop_signal.py` averages over `-s2/-s3`
for math exactly as it already did for IF, and takes the math benchmark from `$MATH_TASK`). The math
column moved a LOT — `mean_reward_std` **+0.83 → +0.37**, `learnable` +0.93 → +0.49 — so the pooled
winner's margin shrank. **The ranking survived; the strength did not.** Old (single-seed-math) pooled
numbers are kept in parentheses below for comparison.

**Pooled cross-domain Spearman vs HELD-OUT post-RL (the cross-domain test), 3-seed both domains:**
`mean_reward_std` **+0.61** (was +0.82) · `grad_available`/`learnable_band` +0.54 (+0.73) ·
`pass@16` +0.31 (+0.58) · `sft_only_acc` +0.11 (+0.43) · `probe_pass_rate`/`mean_follow` +0.11 (+0.35) ·
`sft_val_loss` +0.06 (+0.36) · `terminated_frac` **+0.02** (−0.12).

- **WINNER (still) = the post-SFT model's within-group REWARD VARIANCE on the RL prompts
  (`mean_reward_std`).** It is positive in BOTH domains (IF Spearman +0.71, math +0.37 held-out),
  which nothing else manages — but at +0.61 pooled vs `learnable`'s +0.54 the two are **no longer
  separable at this n**. The honest statement is "a reward-spread family metric wins", not
  "`mean_reward_std` specifically".
  Mechanistically it is exactly GRPO's fuel: advantage = (reward − group_mean)/group_std, so a dose
  with more within-group reward spread has more to exploit → higher RL endpoint. The equivalent
  "gradeable/learnable fraction" (`grad_available` = `learnable_band`, binary reward) and `pass@16`
  are the same underlying signal (reward spread / elicitation ceiling) and also generalize (+0.73 /
  +0.58 pooled).
- **The intuitive metrics FAIL cross-domain:** `sft_only_acc` predicts IF beautifully (+0.93) but
  **inverts on math (−0.31)** (the math-p00 stress point: SFT-only acc 0.20 but post-RL 0.42 —
  RL substitutes for SFT). `sft_val_loss` ≈ 0 pooled (+0.06; loss keeps falling while RL is flat — its
  lone strong showing, +0.90 on math, rests on 5 points and flips sign on the saturated benchmark).
  `terminated_frac` is a NON-predictor (pooled +0.02): **math-p00 terminates 0.000 — identical to
  IF-p00 (0.0005) — yet math RL-from-base works and IF's is weak.** This kills the "termination
  transition" as a stop signal, on top of Study C's earlier critical-test null.
- **Why reward-variance unifies:** at math-p00 the base already has `mean_reward_std` 0.203 / pass@16
  0.54 (it reaches correct \boxed{} answers within the sample budget) ⇒ RL-ready from step 0 ⇒ high
  post-RL at p00. At IF-p00 the spread is lower (0.176) and rises with SFT ⇒ post-RL rises with dose.
  So the *same* signal explains both the IF rise and the math flat-from-base.
- **Practical stop rule:** run the cheap probe (16 samples × few-hundred RL prompts) on SFT
  checkpoints; **stop SFT once `mean_reward_std` (equivalently pass@16 / gradeable-fraction) stops
  rising** — it plateaus early (math at p00, IF by ~t036–t059), and post-RL is flat/declining beyond
  that. Near-optimal post-RL is reached at p20 (math) / ~t050–t059 (IF); it does NOT keep improving.
- **Math held-out target = OlympiadBench** (the non-saturated regime, §D2); saturated MATH-500 (§D1)
  was deliberately EXCLUDED as a target (no headroom ⇒ uninformative). **Robustness across math
  benchmarks (checked all 4, re-run on 3-seed means via `MATH_TASK=<task>`):** the ranking is stable
  regardless of which benchmark scores post-RL — **reward_std ranks #1 in every column**
  (Olympiad +0.61, AMC-23 +0.56, MATH-L5 +0.77, MATH-500 +0.54; mean +0.62), gradeable-fraction
  second in every column (+0.50…+0.65), and `terminated_frac` ≈ 0 throughout (−0.15…+0.19). The one
  reshuffle among the losers is saturated MATH-500, where `sft_only_acc` jumps to +0.70 — a §D1 ceiling
  artifact, not a real predictor. So §E's single-benchmark choice is representative, not cherry-picked.
  (Note the pre-seed-sweep version of this row read Olympiad +0.83 / MATH-L5 +0.60 — the ordering of
  which benchmark looks "strongest" also changed, so don't quote per-benchmark magnitudes.)
- ⚠ **Honest caveats:** small n (6–9 doses/case, pooled 13–15); the reward-spread family metrics are
  mutually correlated; `mean_reward_std` spans a narrow range (~0.17–0.21) so the rank correlation
  rests on fine ordering; math probe used max_tokens 2048 vs IF's 1024. Both domains now have 3 RL
  seeds/dose, which REMOVED the single-seed caveat but also cut the winner's pooled margin to +0.61 vs
  +0.54 for its nearest cousin. The robust claim is DIRECTIONAL — a reward-spread metric beats
  accuracy/loss/termination in both domains — not a precisely-calibrated threshold, and not a
  within-family ranking.

---

## E2. Tested: `signal x headroom` — the gate wins, the product does not (DONE, 2026-08-05)
Candidate stop metric: `Score(x) = [1 - p^G - (1-p)^G] * (c - p)`, aggregated over the probe set —
signal = P(a GRPO group of G is non-degenerate), which is G-aware where `p(1-p)` is not; headroom =
`pass@k (k >> G) - p`, the mass a sharpening RL can still move. Both are necessary conditions, so
the product is zero if either is. Scored retrospectively on all 15 existing checkpoints (IF 9 doses,
math 6) with G=8 (every RL config), n=16 samples/prompt, against the same post-RL targets as §E.
`scripts/analyze_gated_signal.py` -> `eval/stop-signal/gated_signal.{txt,json,csv}`.

**Two exact (not statistical) results, both asserted numerically in the script:**
- **`Score` is not two-dimensional.** For fixed (n, k, G) BOTH factors are deterministic functions
  of the same statistic `c/n`, so `Score = mean_x phi(p_hat(x))` — a fixed kernel on the per-prompt
  pass-rate histogram, the same object `mean_reward_std`, `learnable_band_frac` and `pass@k` all are
  (verified: `max |SCORE - mean(phi(c/n))| = 0.00e+00`). It cannot encode "two conditions"; it only
  changes the kernel's SHAPE. Its whole effect is to tilt the peak from p=0.50 (variance, signal) to
  **p=0.24**. That tilt is insensitive to k above ~16: at n=100 the k=32 and k=100 kernels agree to
  4 decimals for p>0.05, so "k >> G" buys resolution ONLY in the p<5% tail.
- **The gate annihilates exactly what headroom is for.** `signal_G(0) = 0`, so every prompt the
  checkpoint never solves contributes 0 regardless of its headroom. Replacing the same-draws ceiling
  with a dose-independent off-policy one (solved at any dose; `SCORE_REF`) changes the product by
  **0.00e+00**. No better estimate of `c` can rescue the product, because the factors are multiplied.

**Empirically the signal factor ALONE is the best predictor in the whole panel**, and the product is
near the bottom. Pooled cross-domain Spearman vs held-out post-RL (per-case-normalised targets, 3-seed
RL, n=13): **`SIGNAL` +0.85** > `mean_reward_std` +0.83 (§E winner) > `learnable_band` +0.81 >
`4p(1-p)` +0.70 > `pass@16` +0.62 >> **`SCORE` +0.13** > `HEADROOM` +0.03. Same ordering vs the RL
*gain* (`SIGNAL` +0.81 vs `SCORE` +0.28) and vs in-dist reward.
- **Why headroom breaks it:** `ceiling - p` is monotone DECREASING in `p`, and `p` rises with SFT
  dose, so headroom is an anti-dose term (`spearman(HEADROOM_REF, probe_pass_rate) = -1.000` exactly
  — with a fixed ceiling it IS an affine transform of the negative pass rate). Multiplying a rising
  signal by a falling headroom gives a curve that peaks early and then falls: `SCORE` peaks at IF-t036
  and math-p00 and declines, while the IF RL endpoint keeps climbing to t059.
- **Stopping-rule regret** (pick argmax dose, read off what RL achieved, as % of the dose span):
  on IF/held-out — the only case with real dynamic range — `pass@16` picks t059 exactly (**0% regret**),
  `probe_pass_rate` 14%, and **`SCORE` 50%**. On math every kernel rank-ties (6 doses, span 2.4 se on
  MATH-500 / noisy on the hard sets), so math cannot separate any of these.
- **`SIGNAL` vs `mean_reward_std` is NOT separable at this n** (+0.85 vs +0.83, 13 points, 14
  predictors, no multiple-comparison correction survives). The defensible claim is the same
  family-level one §E made — plus the narrower, mechanistically-motivated preference for the G-aware
  form, which at G=8 upweights the rare-success tail ~2x relative to `p(1-p)` (p=0.02: 0.150 vs 0.078
  of max) and is the quantity GRPO actually samples.

**Verdict / carry-forward.** Keep the G-aware gate `1 - p^G - (1-p)^G` — it is the better-motivated
replacement for `mean_reward_std` and costs nothing (same probe, same histogram). Do NOT multiply by
`(c - p)` from the same probe. If headroom is to add anything it must enter as a *dose-independent
prompt filter* (restrict the probe set to prompts with a nonzero ceiling, once) rather than a
per-prompt multiplicand — otherwise it is a negated pass rate wearing a coverage costume.
**Caveat carried into Study E:** every number here is from probes at max_tokens 1024/2048 where
`terminated_frac` was low, so `p_hat = 0` conflates "cannot solve" with "did not stop in budget".
Study E's n=100 probe at 8192 is the first setting where the p<5% tail — the only region where the
k-choice matters — is measured at all.

---

## 5. Not yet done
- **Study C seed sweep is now DONE (§C5) and the answer is FLAT** — the upper region is a
  plateau, the C3/C4 "peak at t059" was one lucky seed. Optional follow-up: a held-out
  google/IFEval re-eval across all 3 seeds (C4 was seed-1 only, so its dose-shape is contaminated);
  and, if the B-vs-C contrast is to be pushed, ≥2 seeds on Study B's plateau to test whether B's
  own +12.2-pt scissor survives replication (all B points are n=1).
- **Study D seed sweep is now DONE (§D4) and the substitution result HELD** (p00 best, 15/15
  comparisons; mid-dose gaps significant). Remaining Study-D follow-ups: a **max_completion ≥ 2048
  rerun** so the in-distribution reward stops being clip-limited (§D3) and can corroborate the
  held-out curve; and p20-vs-p00 needs more seeds if the exact top-of-curve ordering ever matters
  (t = 2.4 at n=3).
- **Study B:** p30/p70/p90 RL (deliberately skipped — the step is already localized to p30→p40);
  seeds >1 anywhere (all Study-B points are single-seed, so within-plateau diffs are noise);
  tighter error bars on the p40–p100 plateau (larger N + paired bootstrap) to test whether the
  faint `mean_follow` uptick at p90/p100 is real.
- **Deferred by decision:** summarization + helpfulness RL via reward models (TL;DR prefs,
  HelpSteer2) — see memory `summ-help-rl-deferred`.
- **Study A:** seed2/seed3 RL; p10–p40 dose sweep; MATH-500/AIME; mixed-mode re-SFT decision.
