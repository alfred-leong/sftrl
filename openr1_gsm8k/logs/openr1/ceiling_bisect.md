# Study E — generation-batch ceiling bisection

Measured 2026-08-07T03:53:35Z on GPUs `4,5` (2), policy `openr1-bs128head-p20`.
max_prompt_tokens 768 + max_completion_length 8192
= 8960 tokens per sequence. 4 steps per trial;
step 1 always succeeds, so anything under ~20 steps would be a false PASS.

| completions/step | prompts/step | gen-batch tokens | per_device | grad_accum | result | wall |
|---|---|---|---|---|---|---|
| 64 | 8 | 573,440 | 1 | 32 | PASS | 3108s |

**Largest passing generation batch: 64 completions/step**
= 573,440 generation-batch tokens.

The stall depends on the SEQUENCE count, not on how it splits into
prompts x group size, so this budget can be spent either way:

| num_generations | prompts/optimizer step | optimizer steps for TARGET_PROMPTS=2000 |
|---|---|---|
| 8 | 8 | 250 |
| 16 | 4 | 500 |

Pick num_generations using `grad_available@8` vs `@16` from
`eval/openr1/passk/summary.txt` (Task 6): a larger group only earns its cost
where it converts all-zero groups into non-zero advantage. Watch the optimizer
step count in the last column -- Study D ran 2,000, and an undertrained run
compresses the dose differences this study exists to measure.

Launch phase4 with `COMPLETIONS=64` AND the matching `NUM_GEN`
(this sweep ran NUM_GEN=8).
