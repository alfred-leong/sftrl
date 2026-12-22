# Llama-3.2-3B: why the chat template was replaced (2026-11-15)

The first Llama setup used the Llama 3 chat template (`<|start_header_id|>role<|end_header_id|>\n\n ... <|eot_id|>`).
Its $8 GRPO smoke test had reward 0.000 on all 1,024 rollouts of step 1. Diagnostic: the base model
(`models/Llama-3.2-3B`, weights unchanged) sampled on the 100 validation prompts, 8 samples each.

| Prompt / sampling | Correct (RL grader) | Correct, lenient* | Problems solved in 8 tries | Has `\boxed{}` | Hit 8,192 cap |
|:--|--:|--:|--:|--:|--:|
| Llama 3 chat template + system prompt, temp 1.0 (RL rollout setup) | 0.0% | 0.0% | 0% | 14% | 4% |
| Same, temp 0.6 (eval setup) | 0.0% | 0.0% | 0% | 20% | 81% |
| Plain `Problem: ... Solution:` prompt, no chat tokens, temp 0.6 | 0.9% | 0.9% | 5% | 28% | 36% |

\* last `\boxed{}` anywhere, ignoring the `</think>` rule.

With the chat template the outputs are not maths at all: multilingual word salad, hex strings,
repeated phrases. The header/eot tokens are untrained in the base model: all 254 special tokens other
than `<|begin_of_text|>`/`<|end_of_text|>` share one placeholder embedding (norm 0.64 vs 1.15 for
ordinary tokens), and a 3-turn prompt contains ~9 of them. Qwen3 bases have the same kind of untrained
chat tokens (`<|im_start|>`/`<|im_end|>`) but handle them (original-weights val mean@8 0.231 / 0.261);
their placeholder norm is smaller (24-32% of an ordinary row vs 56%) and their pretraining includes far
more chat/reasoning-formatted data.

Decision (user, 2026-11-15): switch Llama to a plain-text template for both arms:
`<|begin_of_text|>System: {system}\n\nUser: {problem}\n\nAssistant:\n`, responses ending with the trained
`<|end_of_text|>` (`src/prepare_llama.py`, `configs/exp/llama-3.2-3b/data.yaml`). The chat-template SFT
runs were discarded (metadata in `runs/llama-3.2-3b/_superseded_chat_template/`). The SFT throughput
calibration was kept (same model and sequence lengths up to a few prompt tokens).

Even without the chat tokens, the base solves ~1% of samples (5% of problems at least once in 8), so
pure RL starts with a very weak learning signal.
