# Custom lm-eval task configs

Passed to `lm_eval --include_path` by `scripts/run_lm_eval.sh`. Currently empty — the
downstream eval uses lm-eval **built-ins** (no custom YAML needed).

## Downstream benchmark set (SFT→RL axis)

All four are lm-eval 0.4.12 built-ins, matched to our training mixture:

| task | skill | metric | notes |
|---|---|---|---|
| `gsm8k` | math | `exact_match,none` (flexible-extract) | SFT mix ~40% math + RL DeepScaleR/DAPO-Math |
| `humaneval` | code | `pass@1,none` | executes generated code (see unsafe-code note) |
| `ifeval` | instruction following | `inst_level_strict_acc,none` | ⚠️ **in-distribution** — RL trained on `google/IFEval`'s train split (341/541 prompts). Read as "did RL sharpen trained behavior", not generalization. |
| `truthfulqa_mc2` | truthfulness / general | `mc2`/`acc,none` | NOT targeted by SFT or RL → regression probe |

## Two flags that matter (both baked into `run_lm_eval.sh`)

- **Thinking OFF.** Every SFT/RL run uses `enable_thinking=false`. Qwen3's chat template
  injects the empty `<think>\n\n</think>` block *only* when thinking is off; undefined ⇒
  thinking ON, and the base / less-SFT'd models reason past the token cap and never emit an
  answer. Enforced via the vLLM backend's native `enable_thinking=False` model arg together
  with `--apply_chat_template`. This makes the benchmark numbers comparable to the RL
  `eval_reward` series.
- **`--confirm_run_unsafe_code`** (+ `HF_ALLOW_CODE_EVAL=1`) — HumanEval runs model-generated
  code locally; without these the code tasks refuse to execute and pass@1 is empty.

BigCodeBench and LiveCodeBench are NOT in lm-eval 0.4.12; they would need their native
packages run separately. Add custom task YAMLs here if we later wrap additional benchmarks.

---

## Study E task family (`openr1_*`) — held-out math at 8192 tokens

Five tasks, added for the OpenR1-Math SFT → DAPO-Math GRPO study. They are **separate
from** the Study D `*_verify` tasks and neither replaces nor modifies them.

| task | dataset | n | protocol | metric key |
|---|---|---|---|---|
| `openr1_math500` | `HuggingFaceH4/MATH-500` | 500 | greedy | `exact_match,none` |
| `openr1_minerva` | `math-ai/minervamath` | 272 | greedy | `exact_match,none` |
| `openr1_aime2024` | `Maxwell-Jia/AIME_2024` | 30 | avg@8 | `exact_match,avg8` |
| `openr1_aime2025` | `math-ai/aime25` | 30 | avg@8 | `exact_match,avg8` |
| `openr1_amc23` | `math-ai/amc23` | 40 | avg@8 | `exact_match,avg8` |

Three things about them are easy to get wrong:

1. **`doc_to_text` is the BARE problem.** Study E's SFT data ships its own R1-style
   system prompt (`sft2rl.paper_prompts.OPENR1_SYSTEM`) and its GRPO rollout uses the
   same string, so the eval must too — supplied via `SYSTEM_INSTRUCTION=... ` →
   `--system_instruction` in `run_lm_eval.sh`. The Study D tasks instead bake
   "Please reason step by step…" into the user turn; using those for a Study E policy
   would double-instruct it.
2. **avg@8 needs an explicit `filter_list`.** Without one, lm-eval installs a default
   `take_first` filter that discards all but the first of the `repeats` generations
   *before* `process_results` runs — the score would carry single-sample variance while
   being labelled avg@8. The three sampled tasks declare `take_first_k` with `k: 8`,
   which is why their metric key is `exact_match,avg8` and not `exact_match,none`.
   Scoring is `hardmath_utils.process_answer_avgk` / `process_Answer_avgk`, which
   average over all candidates; the plain `process_answer` family reads `results[0]`.
3. **`openr1_amc23` ≠ `amc23_verify`.** The former is `math-ai/amc23` (40 problems, the
   MathArena AMC-2023 set); the latter is `AI-MO/aimo-validation-amc` (83 problems
   spanning AMC 2022 *and* 2023). Study D's numbers depend on the old one, so both stay.

**Contamination.** 30% of AMC-2023 and 2.4% of MATH-500 were found inside
`open-r1/DAPO-Math-17k-Processed`. The colliding *training* rows were removed
(`configs/rl/openr1/decontam_blocklist.json`, 33 prompts, 0.24% of the RL set) so the
benchmarks stay intact at full size. `scripts/verify_decontam.py` re-audits the built
dataset and exits non-zero on any residual overlap.

**Minerva caveat.** Its gold answers are free-form scientific values (`1.6`, `4.5e33`)
rather than the integers AIME/AMC use. They are scored by the same `math_verify` path as
everything else here; check the `--limit 8` smoke output before trusting the column.
