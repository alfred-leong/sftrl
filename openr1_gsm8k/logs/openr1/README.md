# Study E — OpenR1-Math SFT → DAPO-Math GRPO (long-CoT, 8192 tokens)

Built 2026-08-04. **This first run is the `bs128` arm only**; the batch-size axis
(32/64/128/256) is scaffolded but not launched.

## The question

Studies C and D found that SFT dose barely gates the RL endpoint, but Study D's math
answer was confounded twice: Qwen3-4B-Base was near-saturated on MATH-500 (0.706), and
~80% of GRPO rollouts were clipped at the 1024-token completion cap, so reward was
length-limited rather than capability-limited. Study E removes both confounds — long-CoT
data at full 8192 length, on benchmarks with real headroom — and adds a **pass@100
coverage probe** on a frozen set of RL-training prompts at every SFT dose.

> On long-CoT math at full length, where along the SFT dose axis does pass@100 coverage
> of the RL training distribution develop, and does that dose gate where GRPO lands on
> held-out math?

## Status

| phase | what | state |
|---|---|---|
| 0 | data loaders, reward registration, SFT + RL corpora built | **done** |
| 1 | contamination check + decontamination, verified | **done** |
| 2 | SFT configs + runner | code done — **needs GPUs** |
| 3 | quintile merge | code done |
| 4 | pass@100 probe (set frozen) | code done — needs GPUs |
| 5a | generation-batch ceiling bisection | code done — needs GPUs, **human gate** |
| 5 | GRPO, 6 doses | code done — needs GPUs |
| 6 | held-out benchmarks | code done — needs GPUs |

Nothing has trained yet. Everything above the GPU line is verified: see
[frozen.md](frozen.md) for the measured corpus facts and the three values that must not
drift, and the test files listed at the bottom.

## Launch

Pick GPUs first. **Legal counts are 2, 4, 8 or 16** — `per_device_train_batch_size` is 2
and `per_device x n_gpus` must divide 32 so the deferred `bs032` arm stays expressible.
The 3-GPU `ddp3.yaml` from Study D cannot be used.

```bash
# whole pipeline, stopping at the Phase 5a human gate
setsid nohup env ARM=bs128 SFT_GPUS=4,5,6,7 RL_GPUS=4,5 EVAL_GPUS=6 \
  bash scripts/run_openr1_pipeline.sh >/dev/null 2>&1 &

# read logs/openr1/ceiling_bisect.md, then continue
setsid nohup env ARM=bs128 SFT_GPUS=4,5,6,7 RL_GPUS=4,5 EVAL_GPUS=6 COMPLETIONS=8 \
  bash scripts/run_openr1_pipeline.sh >/dev/null 2>&1 &
```

Or run phases individually — each is resumable and takes `ARM=` / `GPUS=`:
`run_openr1_sft.sh` → `run_openr1_phase3.sh` → `run_openr1_passk.sh` →
`run_openr1_ceiling_bisect.sh` → `run_openr1_phase4.sh` → `run_openr1_phase5.sh`.

Always launch detached with `setsid nohup`: harness background tasks get SIGTERM'd when
the session stops.

## Rough cost (bs128 arm)

| phase | estimate |
|---|---|
| SFT (385M tokens, 2 epochs, 8192, LoRA + grad-ckpt) | ~8–14 h on 4×H200 |
| merge (6 policies) | ~15 min |
| pass@100 (6 models × 10,000 generations) | ~5–8 GPU-hours |
| ceiling bisection (3 × 20 steps) | ~1–2 h |
| GRPO (6 doses, ~2,000 prompts each) | dominant; depends on 5a |
| held-out benchmarks (8 models) | a few GPU-hours |

## The open risk

At `max_prompt_tokens` 768 + `max_completion_length` 8192, one sequence is 8,960 tokens.
The documented ~98k generation-batch stall ceiling (FINDINGS §4) would allow only ~11
completions/step, i.e. **one GRPO group of 8 = one prompt per optimizer step** — much
noisier than Studies B–D's 24–32 completions/step. That ceiling was measured on a
different model at `vllm_max_model_len` 3200, so Phase 5a re-measures it (20-step trials
at 8/16/24; step 1 always succeeds, the stall hits step 2+). If it still binds at 8, RL
proceeds at 1 prompt/step and **that fact belongs in the write-up**, not in a footnote.

## Things that were found while building this, worth not rediscovering

- **`open-r1/OpenR1-Math-46k-8192` does not exist.** The dataset is
  `Elliott/Openr1-Math-46k-8192`, and its schema is verl-style (`prompt`/`target` chat
  lists), not `messages`.
- **AMC-2023 was 30% contaminated** by the RL training set (`math-ai/amc23` ∩
  DAPO-Math-17k-Processed = 12/40), MATH-500 2.4%. Decontaminating the *training* side
  cost 33 prompts (0.24%). Two bugs in the first blocklist pass — keeping only the best
  near-match, and short-circuiting after an exact hit — left 7 duplicates behind and were
  only caught by auditing the built artifact rather than the hub data. Hence
  `scripts/verify_decontam.py`, which is independent of the checker.
- **lm-eval silently breaks avg@k.** Without an explicit `filter_list`, the default
  `take_first` filter discards all but the first of `repeats` generations before
  `process_results` runs; the score would carry single-sample variance under an avg@8
  label. The three sampled tasks declare `take_first_k` with `k: 8`, which also changes
  their metric key to `exact_match,avg8`.
- **`openr1_amc23` ≠ `amc23_verify`.** The existing task points at
  `AI-MO/aimo-validation-amc` = 83 problems spanning AMC 2022 *and* 2023.
- Only **0.43%** of OpenR1 rows exceed 8192 Qwen3 tokens, so `drop_overlong` costs almost
  nothing while removing the "never stop" teaching signal that truncation creates.

## Verification already run

```
PYTHONPATH=src python tests/test_rewards.py            # incl. math_dapo_proc routing
PYTHONPATH=src python tests/test_passk.py              # pass@k vs closed form + Monte Carlo
PYTHONPATH=src python tests/test_openr1_sft_format.py  # masking, prompt identity, drop_overlong
PYTHONPATH=src python tests/test_ifeval_rlvr.py        # unchanged, still green
PYTHONPATH=src python scripts/verify_decontam.py       # PASS: 0 leaks on all five sets
```

`tests/test_rewards.py` was `ImportError`-ing before this study (it imported
`math_reward`, which only exists nested inside `make_math_reward()`); that is fixed.

## Still to verify on GPUs (in this order)

1. **SFT smoke** — `MAX_STEPS=20 ARM=bs128 GPUS=... bash scripts/run_openr1_sft.sh`:
   confirms 8192 fits at `per_device=2` with grad-checkpointing, and gives a real
   tokens/s for the wall-clock estimate. Check the log line
   `effective global batch = 2 x N x M(world) = 128`.
2. **pass@k smoke** — `probe_learnability.py` on `merged/openr1-p00` with `--n 8` and a
   small probe set; confirm the engine starts at `max_model_len=9216`.
   ⚠ needs the env bin on `PATH` or vLLM init dies on the flashinfer/ninja JIT.
3. **lm-eval smoke** — `--limit 8` on the base model across all five tasks; confirm
   `--system_instruction` renders, that `samples_*.jsonl` shows 8 distinct generations
   per doc on the avg@8 tasks, and that the Minerva column is not all zeros (its gold
   answers are free-form scientific values, unlike AIME/AMC integers).
4. **Ceiling bisection** — Phase 5a, before any long GRPO run.
