# AESL arm — findings (E1, E2)

Plan: `logs/aesl_plan.md`. Figure and tables: `results_aesl/aesl_signals_vs_step.png`,
`results_aesl/aesl_signals.csv`, `results_aesl/aesl_picks.csv` (from `scripts/aesl/report.py`).

## Setup

- Checkpoints: `sft2rl/sft-aesl-reproduce` — Qwen2.5-7B-Instruct (base) and CE-loss SFT
  steps 100, 200, 300, 468. Step 400 is skipped (no post-RL run).
- Target: the friend's GRPO run (120 steps from each checkpoint), averaged over the six
  benchmarks: base 40.29, s100 39.93, **s200 41.44**, s300 40.26, s468 38.59.
- Prompts: all six target benchmarks (aime24 30, aime25 30, amc23 40, math500 500,
  minerva 272, olympiad 674) = 1,546. Two olympiad prompts (0334, 0335) are over the
  1,024-token prompt cap, so 1,544 are used, the same set for every model.
- Generation: vLLM, 32 samples per prompt, max_tokens 8192, `<think>\n` prefilled (the
  arm's SFT/GRPO/eval format), graded with the friend's grader (understand-r1-zero
  `boxed_reward_fn`).
  - **t06** — temp 0.6 / top_p 0.95 (how the target was scored) → pass@k.
  - **t10** — temp 1.0 / top_p 1.0 (the RL rollout distribution) → entropy family,
    UMPIRE, Self-BLEU.
- UMPIRE@16 = logdet + alpha × quadratic entropy, with alpha fitted as in the math-gsm
  arms (`scripts/aesl/fit_alpha.py`: |median logdet / median quad| on a 10% dev split of
  all five checkpoints' prompts pooled, per k, frozen). Fitted alpha at k=16: 7.54 (eval),
  8.29 (Qwen2.5 RL), 7.92 (Qwen3 RL). Before 10-07 we used alpha=1, at which the logdet
  term (~8x larger) decided the sum and UMPIRE picked s468; see "UMPIRE alpha" below.
- UMPIRE embeddings: the full completion (no prompt), mean-pooled last hidden
  state, each checkpoint embedding itself (as in math-gsm).
- Self-BLEU: Texygen's procedure (pooled, 500 samples) and our per-prompt variant;
  grams 2–5. Grams 2, 3 and 5 rank the checkpoints the same as gram 4.
- Five checkpoints is a **selection** study: which checkpoint does each signal pick, and
  how far is it from the post-RL best. No Spearman at n=5.

## E1 — diversity over SFT steps

| | base | s100 | s200 | s300 | s468 |
|---|---|---|---|---|---|
| Post-RL target | 40.29 | 39.93 | **41.44** | 40.26 | 38.59 |
| Token entropy | 0.213 | **0.490** | 0.366 | 0.325 | 0.274 |
| Predictive entropy | 0.218 | **0.521** | 0.378 | 0.333 | 0.280 |
| Self-BLEU-4 pooled (lower = more diverse) | 0.669 | **0.590** | 0.603 | 0.607 | 0.603 |
| Self-BLEU-4 per prompt | 0.842 | **0.736** | 0.772 | 0.775 | 0.773 |

- **The paper's inverted U reproduces, and peaks where the paper says: step 100.** Every
  diversity measure rises from base to s100 and falls after it.
- Entropy keeps falling steadily after s100. Self-BLEU drops once (s100 → s200) and is
  then flat: s200, s300 and s468 differ by less than 0.005.
- **But the post-RL best is s200, not s100.** Peak diversity is one checkpoint early.

Truncation check (`curves/t10_entropy_finished_only.json`, `self_bleu/t10_*_finished.json`):
about 39–40% of SFT samples hit the 8192 cap at temp 1.0, against <0.1% for base. Cut-off
samples have higher token entropy (by ~0.1 nats), but all four SFT checkpoints are cut
off at the same rate, and on finished samples only the order is unchanged for token
entropy (s100 0.466 > s200 0.337 > s300 0.297 > s468 0.246 > base 0.213) and for
Self-BLEU-4 (s100 lowest in both variants). Truncation does not explain the diversity
peak.

## E2 — which checkpoint each signal picks

| Signal (pick rule) | Picks | Post-RL of pick | Short of s200 by |
|---|---|---|---|
| Token entropy (max) | s100 | 39.93 | 1.51 |
| Predictive entropy (max) | s100 | 39.93 | 1.51 |
| Self-BLEU-4 pooled (min) | s100 | 39.93 | 1.51 |
| Self-BLEU-4 per prompt (min) | s100 | 39.93 | 1.51 |
| Quadratic entropy (max) | s100 | 39.93 | 1.51 |
| Tail mass (max) | s100 | 39.93 | 1.51 |
| First-sample NLL, temp 0.6 and 1.0 (max) | s100 | 39.93 | 1.51 |
| grad_available, temp 0.6 (max) | s100 | 39.93 | 1.51 |
| mean_reward_std, temp 0.6 (max) | s100 | 39.93 | 1.51 |
| grad_available, temp 1.0 (max) | base | 40.29 | 1.15 |
| mean_reward_std, temp 1.0 (max) | base | 40.29 | 1.15 |
| pass@1, pass@8, pass@32 (max) | base | 40.29 | 1.15 |
| UMPIRE@16, fitted alpha (max) | s100 | 39.93 | 1.51 |
| logdet term @16 (max) | s468 | 38.59 | 2.85 |

**No signal picks s200.** Every diversity/uncertainty signal from the token level picks
s100 (UMPIRE with the fitted alpha included), pass@k picks base, and the logdet term
alone picks s468 — the worst checkpoint after RL.

grad_available and mean_reward_std are the only picks that depend on a setting: at
temp 0.6 they pick s100, at temp 1.0 (the temperature GRPO samples at) they pick base.
At temp 0.6 the s100 lead is small (grad_available 0.554 vs base 0.514), and
mean_reward_std at temp 0.6 picks base instead if averaged per benchmark (see
Verification). Neither picks s200 in any variant.

Notes per family:

- **Entropy family and Self-BLEU** rank s200 second, directly after the peak. Among the
  SFT checkpoints after the peak (s200, s300, s468), entropy's order matches the target's
  order exactly. The miss is only the peak itself.
- **pass@k at 8192 tokens is mostly measuring truncation.** ~38% of every SFT checkpoint's
  t06 samples are cut off, against 0.6% for base, and a cut-off answer scores as wrong.
  Base wins every k. Among SFT checkpoints only, pass@1 picks s300 and pass@4 and above
  pick s468 (the worst after RL). This does not say pass@k fails in general — only that
  it fails at this token cap. The friend's eval cap is not known to us.
- **UMPIRE (fitted alpha) follows entropy**, peaking at s100. Its two parts disagree:
  the quadratic-entropy part follows token entropy (peak at s100), the logdet part is
  lowest at s100 and rises steadily to s468. At alpha=1 the logdet part dominated and
  UMPIRE picked s468; with the fitted alpha (~7.5) the quadratic part does. Each checkpoint embeds with its own weights, so
  the logdet part is not on a shared scale across checkpoints; part of its trend is the
  encoder moving.

## Bottom line

- E1: yes, the inverted U is there, and it peaks at step 100 as in the paper.
- E2: "stop SFT at peak diversity" picks s100 here, 1.51 points below the post-RL best
  (s200). pass@k's pick (base) is 1.15 below the best, and the logdet term's (s468) is 2.85 below.
  No signal we have picks s200.

## Open

- A pass@k rerun with a larger token cap would show whether truncation is the whole
  reason pass@k picks base.
- UMPIRE with one shared encoder (e.g. base) would remove the encoder-moving part of the
  logdet trend.

## Verification (2026-10-04)

Every plotted number was recomputed from the raw files, without the pipeline code:

- **Prompt alignment.** All 10 runs hold the same 1,544 prompts in the same order; the
  gold answer stored with every sample matches the data file (0 mismatches), and the
  two dropped rows are olympiad-0334/0335 in every run. `report.py` now asserts this.
- **Scores.** 400 random samples per t06 model re-graded with the grader: 0/2,000
  disagree with the stored score. Stored `correct_counts` and finished fractions match a
  recount from the completions.
- **Entropy family.** Token entropy, tail mass and predictive entropy recomputed with
  numpy from the logprobs sidecar match the curves to 4 decimals. No sample is missing
  logprobs (49,408 rows per model, 0 missing positions).
- **UMPIRE.** At k=32 (one subset, no resampling) logdet, quadratic entropy and UMPIRE
  recomputed with `numpy.linalg.slogdet` from the npz match the curves to 4 decimals.
  Every sample has an embedding.
- **Self-BLEU.** Per-prompt values recomputed with a literal copy of Texygen's
  `get_bleu_parallel` loop (nltk 3.9.4) match the stored values exactly (difference 0).
  The pooled variant differs from Texygen in one documented way: it draws the 500
  samples at random (seed 0) instead of taking the first 500, which in our files would
  be the first ~16 prompts (aime only).
- **vLLM logprobs** are `raw_logprobs` (vLLM 0.22.1 default): computed before temperature
  and top_p, so the entropy family measures the model's own distribution. The logprobs
  sidecar metadata and the `first_gen_nll` docstring in `probe_learnability.py` said
  "temperature 1.0" for every run; fixed to record the real sampling settings. The t06
  base sidecar on disk still carries the old label (its summary JSON is correct).

Aggregation check. pass@k is averaged within each benchmark and then over the six (as
the target is); every other signal is averaged over all 1,544 prompts, where olympiad
and math500 are 76% of the weight. Averaging per benchmark instead leaves every
entropy and Self-BLEU pick unchanged (s100), and moves only mean_reward_std at temp 0.6
(s100 → base). Per benchmark, token entropy reads base 0.235, s100 0.518, s200 0.398,
s300 0.357, s468 0.306 — within ~0.02 of the paper's Figure 2a (0.21, 0.53, 0.40,
0.36, 0.33).

Matching the paper's Figure 2 (read off the figure, ±0.005):

| SFT step | 0 | 100 | 200 | 300 | 468 |
|---|---|---|---|---|---|
| Paper entropy | 0.21 | 0.53 | 0.40 | 0.36 | 0.33 |
| Ours, predictive entropy (over prompts) | 0.22 | 0.52 | 0.38 | 0.33 | 0.28 |
| Paper self-BLEU | 0.825 | 0.696 | 0.708 | 0.716 | 0.710 |
| Ours, Self-BLEU-4 per prompt | 0.842 | 0.736 | 0.772 | 0.775 | 0.773 |
| Ours, Self-BLEU-5 per prompt | 0.798 | 0.655 | 0.701 | 0.705 | 0.705 |
| Ours, Self-BLEU-4 pooled | 0.669 | 0.590 | 0.603 | 0.607 | 0.603 |
| Paper post-RL (Fig. 1b) | ~38.1 | ~41.5 | ~41.2 | ~40.7 | ~40.2 |
| Friend's post-RL | 40.29 | 39.93 | 41.44 | 40.26 | 38.59 |

The diversity curves reproduce; the post-RL curve does not. In the paper post-RL peaks
at step 100 with diversity; in the friend's run it peaks at step 200.

## Same battery on 64 RL training prompts (2026-10-05)

Prompts: 64 drawn uniformly (seed 0) from `data/rl_15360.jsonl`, the questions the
friend's GRPO trained on (`scripts/aesl/build_rl_probe_set.py`; our rendering reproduces
their pre-rendered GRPO prompt byte for byte, including Qwen's default system message).
Same settings as the eval run: 32 samples, 8192 tokens, t06 (0.6/0.95) and t10 (1.0/1.0),
friend's grader. Outputs: `gen_rl_t06/`, `gen_rl_t10/`, `results_aesl/aesl_rl_*`
(`report.py --set rl`; pass@k is a plain mean over the 64 prompts).

| | base | s100 | s200 | s300 | s468 | Picks | Eval-set pick |
|---|---|---|---|---|---|---|---|
| Post-RL target | 40.29 | 39.93 | **41.44** | 40.26 | 38.59 | s200 | s200 |
| pass@1 (t06) | 47.8 | 41.4 | 47.3 | 47.9 | **49.8** | s468 | base |
| pass@32 (t06) | **84.4** | 73.4 | 75.0 | 76.6 | 75.0 | base | base |
| grad_available t06 / t10 | **0.750 / 0.797** | 0.688 / 0.719 | 0.625 / 0.641 | 0.656 / 0.625 | 0.656 / 0.719 | base | s100 / base |
| Token entropy (t10) | 0.215 | **0.508** | 0.377 | 0.338 | 0.281 | s100 | s100 |
| Predictive entropy (t10) | 0.220 | **0.539** | 0.387 | 0.347 | 0.286 | s100 | s100 |
| UMPIRE@16, fitted alpha 8.29 | −0.396 | **+0.975** | +0.395 | +0.259 | +0.036 | s100 | s100 |
| Self-BLEU-4 pooled | 0.807 | **0.711** | 0.738 | 0.738 | 0.742 | s100 | s100 |
| Self-BLEU-4 per prompt | 0.824 | **0.729** | 0.765 | 0.765 | 0.768 | s100 | s100 |

- Every diversity/uncertainty signal makes the same pick on 64 RL prompts as on the 1,544
  eval prompts, and the values are close too (token entropy 0.215/0.508/0.377/0.338/0.281
  vs 0.213/0.490/0.366/0.325/0.274 on eval). 64 prompts are enough to reproduce the
  diversity curve.
- The rollout statistics and pass@1 move: pass@1 picks s468 (eval: base), grad_available
  at temp 0.6 picks base (eval: s100). On 64 prompts one prompt moves pass@32 by 1.6
  points and grad_available by 0.016, so these picks rest on one or two prompts.
- Cut-off at 8192 tokens is heavier on RL prompts: 43–49% of SFT samples (eval 38–40%).
- Still no signal picks s200.

## Qwen3-4B-Base checkpoints, 64 RL prompts (2026-10-07)

On 10-06 the friend replaced the repo's SFT checkpoints with Qwen3-4B-Base ones (same SFT
data, SFT and GRPO settings). Same 64 RL prompts, same settings; prompts rendered with the
Qwen3 chat template (no system message) + `<think>\n`. Models are `q3_*` in the shared
`gen_rl_*` dirs; `report.py --arm qwen3 --set rl` -> `results_aesl/aesl_q3_rl_*`.

Stop token: the checkpoints' generation_config ends only on `<|endoftext|>`. A 16-sample
check on q3_s200 found 1 sample that wrote `<|im_end|>` and then invented a new problem
for ~700 tokens; every run here also stops on `<|im_end|>` (`--stop_tokens`, recorded in
the summary). Whether the friend's GRPO/eval stopped there is unknown.

Target (repo README, RL 120 steps, six-benchmark average): base 43.02, s100 45.66,
s200 46.59, s300 46.21, s468 **46.83**. It rises to s200 and then plateaus (the README:
46.2–46.8 "within noise"), with no decline at long SFT, unlike Qwen2.5.

| | base | s100 | s200 | s300 | s468 | Pick (all 5) | Pick (SFT only) |
|---|---|---|---|---|---|---|---|
| Post-RL target | 43.02 | 45.66 | 46.59 | 46.21 | **46.83** | s468 | s468 |
| pass@1 (t06) | 17.0 | 48.8 | 52.1 | 52.2 | **54.5** | s468 | s468 |
| pass@32 (t06) | 68.8 | 81.3 | **82.8** | 81.3 | 81.3 | s200 | s200 |
| grad_available (t10) | 0.734 | 0.719 | **0.750** | 0.594 | 0.609 | s200 | s200 |
| Token entropy (t10) | **0.568** | 0.440 | 0.376 | 0.348 | 0.313 | base | s100 |
| Predictive entropy (t10) | **1.649** | 0.462 | 0.387 | 0.356 | 0.319 | base | s100 |
| Self-BLEU-4 per prompt | **0.315** | 0.750 | 0.771 | 0.777 | 0.788 | base | s100 |
| UMPIRE@16, fitted alpha 7.92 | **+3.210** | +0.236 | +0.020 | −0.065 | −0.205 | base | s100 |
| logdet term @16 | **−1.099** | −2.647 | −2.499 | −2.416 | −2.339 | base | s468 |

- **No inverted U.** Diversity is highest at base and falls monotonically with SFT, as in
  our math-gsm 1.7B arm (also a raw base model). "Peak diversity" therefore picks base,
  the worst after RL (43.02).
- **Base's diversity is noise, not exploration.** With the chat template + `<think>` the
  raw base often emits random multilingual tokens and fake chat turns before (sometimes)
  solving the problem; it never writes `</think>`, and pass@1 is 17%.
- **Among the SFT checkpoints only**, the entropy family, Self-BLEU, NLL and the rollout
  statistics at temp 0.6 pick s100 (45.66, the lowest). pass@1 and the logdet term pick
  s468 (the best, 46.83); pass@8/32 and grad_available at temp 1.0 pick s200 (46.59,
  0.24 below). The s200–s468 targets are within the README's stated noise.
- Accuracy-based signals track this target, the reverse of Qwen2.5: here more SFT makes
  the model both more accurate and better after RL, and diversity simply falls with it.

## UMPIRE alpha (2026-10-07)

The curves compute UMPIRE at alpha=1, the `umpire()` default. The math-gsm arms instead
fit alpha (`scripts/math_gsm/fit_alpha.py`), because at alpha=1 the logdet term sits on a
~8x larger scale and decides the sum. `scripts/aesl/fit_alpha.py` applies the same fit
(output `curves/*t10_alpha_fit.json`) and `report.py` now reports UMPIRE with it.

| UMPIRE@16 | base | s100 | s200 | s300 | s468 | Picks |
|---|---|---|---|---|---|---|
| Qwen2.5 eval, alpha=1 (old) | −1.848 | −2.022 | −1.857 | −1.762 | −1.676 | s468 |
| Qwen2.5 eval, fitted alpha 7.54 | −0.610 | **+0.568** | +0.141 | +0.036 | −0.128 | s100 |
| Qwen2.5 RL, fitted alpha 8.29 | −0.396 | **+0.975** | +0.395 | +0.259 | +0.036 | s100 |
| Qwen3 RL, fitted alpha 7.92 | **+3.210** | +0.236 | +0.020 | −0.065 | −0.205 | base (s100 among SFT) |

Fitted alpha by k (eval / Qwen2.5 RL / Qwen3 RL): k=2 2.93/3.32/2.85, k=4 4.98/5.55/5.46,
k=8 6.26/7.56/6.30, k=16 7.54/8.29/7.92, k=32 8.46/9.77/8.85. The pick is the same at every
k from 4 to 32. With the fitted alpha UMPIRE behaves like the entropy family; it does not
pick the post-RL best in any arm.
