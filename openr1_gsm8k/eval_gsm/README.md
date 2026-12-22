# Math-GSM held-out SFT evaluation

This bundle is a reproducible, local evaluator for the SFT checkpoints in
[`sft2rl/math-gsm`](https://huggingface.co/sft2rl/math-gsm).  It contains the
three frozen 300-problem held-out datasets used to report the SFT metrics:

| Benchmark | Rows | Construction |
| --- | ---: | --- |
| GSM8K | 300 | Seed-42 sample from the official test split |
| SVAMP | 300 | Entire test split |
| MultiArith | 300 | Entire 180-row test split plus 120 seed-42 train rows |

Run either evaluator on a **merged standalone checkpoint directory** (not a
PEFT adapter directory):

```bash
# Setting 1: lightweight Transformers cross-check
bash eval/eval_sft.sh /path/to/merged-checkpoint

# Setting 2: original lm-eval + vLLM reproduction (use this to match HF metrics)
bash eval/eval_sft_lm_eval.sh /path/to/merged-checkpoint
```

`sft2rl/math-gsm` stores the LoRA adapters and reference metrics, not standalone
merged model weights. Merge an adapter with Qwen/Qwen3-0.6B-Base first, then
point either script at that merged output directory. Compare its results with
`merged/gsm8k-qwen3-06b/seed1/SFT-metrics.json` in this repository.

## Settings

1. **`eval_sft.sh` — Transformers cross-check.** Uses `AutoModelForCausalLM`
   directly. It is convenient, writes `results.json` and `predictions.jsonl`,
   and is suitable for a fast merge sanity check. It does *not* guarantee
   byte-for-byte generation parity with the published results because the
   original evaluations used vLLM.

2. **`eval_sft_lm_eval.sh` — lm-eval/vLLM reproduction.** Uses the original
   backend and task definitions in `eval/tasks/`. Use this setting when
   comparing against published HF metrics. It writes standard lm-eval result
   files to `lm-eval-results/` by default. Leave its defaults unchanged:
   greedy generation, `max_gen_toks=1024`, `max_model_len=2048`, `TP=1`, and
   `gpu_memory_utilization=0.85`.

Requirements: a CUDA-capable PyTorch installation, `transformers`,
`accelerate`, and `safetensors`.  The script uses `AutoModelForCausalLM` and
greedy decoding (`do_sample=False`) for one completion per problem, with a
maximum of 1,024 new tokens.  It renders exactly this two-message prompt using
the checkpoint tokenizer's chat template with `enable_thinking=False`:

The lm-eval/vLLM setting instead requires lm-eval with vLLM support and a
vLLM-compatible CUDA environment.

1. System: the GSM8K-format instruction asking for `#### <Final numerical answer>`.
2. User: `Question: <question>\nAnswer:`.

Scores are deterministic exact numerical match.  The evaluator prefers the
number following the final `####` marker and otherwise uses the final numeric
token.  It writes `results.json` and `predictions.jsonl` to `--output-dir`
(default: `eval-results/`).

Before evaluating, the script verifies every local dataset file against
`data/fingerprint.json`; do not replace or redraw these files if you want to
compare against published metrics.

The merged checkpoint must preserve the SFT-trained `lm_head`.  In particular,
for Qwen3-0.6B-Base the output head must remain untied after merging; otherwise
the checkpoint can load successfully while silently losing the learned head.
