# Study E — frozen values

These are fixed by the **bs128** run. Recomputing any of them for a later batch-size arm
silently breaks cross-arm comparability, because the arms would no longer share a dose
axis or a probe set. Measured 2026-08-04.

## 1. `eval.token_interval` = **17,520,000**

`configs/sft/openr1/base.yaml`. Derived from the tokenized corpus:

| | |
|---|---|
| train examples (after `drop_overlong`) | 45,391 |
| input tokens / epoch | 192,723,724 |
| epochs | 2.0 |
| total training tokens | 385,447,448 |
| ÷ 22 checkpoints | 17,520,339 → **17,520,000** |

Checkpoint granularity per arm (a checkpoint fires on the first optimizer step that
crosses a multiple of the interval):

| global batch | optimizer steps (2 ep) | steps per checkpoint |
|---|---|---|
| 32 | 2,836 | ~129 |
| 64 | 1,418 | ~65 |
| **128** | **709** | **~32** |
| 256 | 354 | ~16 |

Even the coarsest arm lands within ~half a step of the ideal token mark, so the four
axes are comparable to within ~3% of one interval.

## 2. `train.per_device_train_batch_size` = **2**

Fixes which GPU counts are legal. `per_device × n_gpus` must divide 32 so the deferred
bs032 arm stays expressible with the same per-device batch → **2, 4, 8 or 16 GPUs**.
`configs/accelerate/ddp3.yaml` (3 GPUs, used by Study D) is **not** usable for this study.
`train.expected_global_batch` makes a mismatched launch abort instead of quietly
training a different experiment.

## 3. The pass@k probe set — 100 DAPO prompts, seed 0

`$ROOT/rl_data-openr1/passk_probe`, selection recorded in
`logs/openr1/passk_prompts.json`. Built once; `scripts/build_passk_probe_set.py`
refuses to overwrite it. Every checkpoint of every arm must score this identical set.

## Corpus facts (for reference, not frozen knobs)

**SFT — `Elliott/Openr1-Math-46k-8192`** (note: *not* under the `open-r1` org, which has
no such dataset). 45,792 rows → 45,787 kept (5 lacked `\boxed`) → 45,591 after the
200-row val holdout → **45,391 train** after dropping 196 (0.43%) rows over 8192 Qwen3
tokens. Sequence length: min 669, median 3,999, p95 7,588, mean 4,246.

Label masking verified on 400 random examples: the supervised span is contiguous, starts
at `<think>`, and ends at `<|im_end|>`; 400/400 contain `\boxed` and a closed
`<think>…</think>`. System and user turns are masked.

**RL — `open-r1/DAPO-Math-17k-Processed`, config `en`.** 14,116 rows → 14,042 after
deduping on problem text (74 dups) → 14,009 after decontamination (33 dropped, 0.24%)
→ **13,809 train** + 200 val. Prompt tokens: min 166, median 232, p95 347, p99 500,
max 1,642; `max_prompt_tokens: 768` drops 31 rows (0.22%).

## 4. Decontamination — `configs/rl/openr1/decontam_blocklist.json` (32 entries)

Measured overlap of each held-out benchmark with the training corpora, before any
decontamination (`eval/openr1/contamination.json`):

| benchmark | n | vs DAPO (RL) | vs OpenR1 (SFT) |
|---|---|---|---|
| MATH-500 | 500 | 5 exact + 12 near = **2.40%** | 1 near = 0.20% |
| Minerva | 272 | 0 | 0 |
| AIME-2024 | 30 | 0 | 0 |
| AIME-2025 | 30 | 0 | 0 |
| **AMC-2023** | 40 | 5 exact + 12 near = **30.00%** | 0 |

AMC-2023 at 30% would have been uninterpretable — DAPO is scraped from the same
competition pool. Per the plan, the **training** side is decontaminated so all five
benchmarks stay intact at full size; the cost is 33 of 14,042 RL prompts (0.24%).
The SFT corpus is left as-is (a single 0.2% near hit on MATH-500).

`scripts/verify_decontam.py` re-audits the **built** dataset exhaustively and exits
non-zero on any residual overlap. Current status: **PASS, 0 exact / 0 near on all five.**

Two bugs in the first blocklist pass, both caught by that independent verifier and
worth remembering if this is ever re-run: (1) recording only the best near-match per
benchmark problem left duplicate copies behind; (2) `continue`-ing after an exact hit
skipped the near-scan for that same problem. The blocklist grew 24 → 29 → 32 as each
was fixed. A checker that only reports on the raw hub data cannot catch either — the
audit has to read the artifact that actually reaches GRPO.

The SFT prompt prefix and the RL rollout prompt render **byte-identically** (verified),
which is the property Study D's post-mortem said to guarantee up front.
