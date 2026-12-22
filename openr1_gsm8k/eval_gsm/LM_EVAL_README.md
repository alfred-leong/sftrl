# lm-eval/vLLM reproduction

This directory reproduces the original held-out SFT evaluation backend: `lm-evaluation-harness` with vLLM. It is provided alongside the simpler Transformers-only `eval/eval_sft.sh`.

Run it on a locally merged standalone model directory:

```bash
bash merged/eval/eval_sft_lm_eval.sh /path/to/merged-checkpoint
```

It uses the frozen 300-row GSM8K, SVAMP, and MultiArith data; Qwen ChatML with the GSM8K system instruction; `enable_thinking=False`; greedy decoding; `max_gen_toks=1024`; `max_model_len=2048`; and numerical exact match. It writes standard lm-eval results to `lm-eval-results/` by default.

Requirements: lm-eval with vLLM support, CUDA, and the original evaluation dependencies. Leave defaults unchanged when comparing to published metrics.
