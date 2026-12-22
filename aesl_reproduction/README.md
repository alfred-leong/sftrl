# AESL reproduction — signal check on the SFT checkpoints

> **Training code.** For the SFT and GRPO runs that produced these checkpoints, refer to the AESL
> repository: <https://github.com/LXXXXR/AESL>. This folder holds the results of applying the
> post-SFT signal probes of [`../openr1_gsm8k/`](../openr1_gsm8k/) to those checkpoints.

Question: on your `sft2rl/sft-aesl-reproduce` checkpoints (base, SFT steps 100, 200, 300,
468), does any cheap signal measured **after SFT** pick the checkpoint that is best
**after your GRPO run**? This includes the paper's own criterion: peak diversity
(entropy, Self-BLEU). Two models:

- **Qwen2.5-7B-Instruct** (`eval/`, `rl/`) — post-RL best is step 200 (41.44).
- **Qwen3-4B-Base** (`qwen3_rl/`, added 10-07) — post-RL best is step 468 (46.83), with
  s200/s300/s468 within your stated noise.

Full write-up, including how every number was checked: `findings.md`.

## Short answer — Qwen2.5-7B-Instruct

- **The paper's diversity curve reproduces.** Entropy and Self-BLEU both peak at SFT
  step 100, with values close to the paper's Figure 2 (entropy 0.21 → 0.49–0.54 → 0.27–0.33).
- **But your post-RL best is step 200, so peak diversity picks one checkpoint too early**
  (s100, 39.93: 1.51 below s200). The paper's own post-RL curve peaks at step 100; yours
  does not.
- **No signal picks s200.** Entropy-family, Self-BLEU and UMPIRE pick s100; pass@k and
  the rollout statistics mostly pick base; the logdet term alone picks s468 (the worst
  after RL).
- **The same holds on 64 of your GRPO training prompts** as on the 1,544 eval prompts.
- Our pass@1 at temp 0.6 matches your published post-SFT averages to within 0.3 points,
  so the prompts, `<think>` prefill, grader and 8192-token cap reproduce your eval.

## Short answer — Qwen3-4B-Base (64 RL prompts)

- **No inverted U.** Diversity is highest at base and falls steadily with SFT (token
  entropy 0.568 → 0.440 → 0.376 → 0.348 → 0.313), so peak diversity picks base, the worst
  after RL (43.02). Base's "diversity" is largely noise: with the chat template and
  `<think>` it often emits random multilingual tokens and fake chat turns, never closes
  `</think>`, and has pass@1 17%.
- **Accuracy signals track this target.** pass@1 rises with SFT and picks s468 (the
  best); pass@8/32 pick s200 (0.24 below). Among SFT checkpoints only, entropy and
  Self-BLEU pick s100 (the lowest after RL).
- Targets are the averages in your README; there is no per-benchmark Qwen3 table, so we
  could not cross-check them.
- **Stop token:** these checkpoints' generation_config ends only on `<|endoftext|>`. In a
  16-sample check one q3_s200 sample wrote `<|im_end|>` and then invented a new problem
  for ~700 tokens, so our runs also stop on `<|im_end|>`. Did your GRPO/eval stop there?

## Setup

- Generation: vLLM, 32 samples per prompt, max 8,192 new tokens, response forced to start
  with `<think>\n`, prompt = question + "Please reason step by step, and put your final
  answer within \boxed{}." under the model's chat template (Qwen2.5: default system message; Qwen3: none).
- Grader: understand-r1-zero `boxed_reward_fn` (the one your eval uses).
- Two runs per checkpoint:
  - **temp 0.6 / top_p 0.95** — how your target was scored → pass@k, rollout statistics.
  - **temp 1.0 / top_p 1.0** — the GRPO rollout temperature → entropy family, UMPIRE,
    Self-BLEU.
- Target: your RL-120 six-benchmark average (`results/fig1b.md` for Qwen2.5, the README
  table for Qwen3).
- Five checkpoints only, so this is a **selection** study (which checkpoint does each
  signal's max/min point at), not a correlation study.

## Layout

```
README.md            this file
findings.md          full write-up: results, truncation check, verification, paper comparison
eval/                the six eval benchmarks (1,544 prompts; olympiad-0334/0335 are
                     over the 1,024-token prompt cap and skipped for every model)
rl/                  Qwen2.5: 64 prompts drawn (seed 0) from your data/rl_15360.jsonl
qwen3_rl/            Qwen3-4B-Base: the same 64 prompts
  (each of eval/, rl/, qwen3_rl/ holds:)
  signals_vs_step.png      8 headline signals vs SFT step; dashed line = post-RL best
  all_signals_vs_step.png  every signal (21 panels)
  signals.csv              one row per checkpoint, one column per signal
  picks.csv                the checkpoint each signal picks, and its post-RL score
  prompts_*.jsonl          the exact prompt set (user turn, gold answer, benchmark, id)
  summaries/temp0.6/<m>.json   per-checkpoint run summary: correct_counts per prompt,
  summaries/temp1.0/<m>.json   pass@k, grad_available, mean_reward_std, first-sample
                               NLL, fraction finished under 8192 tokens, settings
  curves/<m>.curve.json    entropy family + UMPIRE terms at k = 1..32 (temp 1.0; the
                           "umpire" field there is alpha=1 — use umpire_alpha_fit.json)
  curves/umpire_alpha_fit.json  fitted alpha per k and UMPIRE per checkpoint
  self_bleu/<m>.json       Self-BLEU gram 2–5, pooled (Texygen) and per prompt
eval/curves/entropy_finished_only.json   token entropy on finished vs cut-off samples
eval/self_bleu/<m>_finished_only.json    Self-BLEU-4 on finished samples only
```

Signal directions: higher = more diverse/uncertain for entropy, tail mass, NLL, UMPIRE;
**lower** = more diverse for Self-BLEU.

## Raw generations (not copied, ~0.5 GB of text + ~9 GB logprobs/embeddings)

`/home/daohieu/maplecg_nfs_public/daohieu/sft2rl-transition-signal/aesl/`
- `gen_t06/`, `gen_t10/` (eval), `gen_rl_t06/`, `gen_rl_t10/` (RL; Qwen3 files are `q3_*`):
  `<m>.json.completions.jsonl.gz` has every completion with its score and finish reason.
- The scripts that produced these files are not part of this repository.

## Caveats

- **8,192-token cap.** Qwen2.5: 38–49% of SFT samples are cut off (base <1%); Qwen3:
  34–43% of SFT samples, and 52% of base samples. This mostly affects
  pass@k (a cut-off answer scores wrong). It does not change any diversity pick: the order
  is the same on finished samples only.
- **UMPIRE** = logdet + alpha × quadratic entropy, with alpha fitted as in our other arms
  (|median logdet / median quad| on a 10% dev split, pooled over the five checkpoints,
  per k; ~7.5–8.3 at k=16; values in `*/curves/umpire_alpha_fit.json`). At alpha = 1 the
  logdet term (~8x larger) would decide the sum and UMPIRE would pick s468. Each
  checkpoint embeds its outputs with its own weights, so logdet is not on one scale
  across checkpoints.
- The paper never defines its Self-BLEU or entropy averaging; `findings.md` shows which of
  our variants match its Figure 2.
