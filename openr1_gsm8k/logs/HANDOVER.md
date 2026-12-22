# math-gsm study — handover to a new machine

Everything needed to pick this up elsewhere: environment, data, what has been run, what is
pending. Written 2026-09-11.

---

## 1. What this study is

Does any cheap measurement on an SFT checkpoint predict how good the RL policy trained
**from** that checkpoint will be? If yes, you can pick the checkpoint to hand to GRPO
without running GRPO.

- **doses** — 20 SFT checkpoints (`ck11`…`ck228`), × 3 SFT seeds
- **target** — `post-RL`: held-out benchmark score of the GRPO policy from that checkpoint
- **signals** — pass@k, grad_available@k, UMPIRE/log-det/entropy family, train/validation loss
- **arms** — `06b` (Qwen3-0.6B-Base) and `17b` (Qwen3-1.7B-Base), same grid, same schema

Findings live in `logs/math_gsm_findings.md` (0.6B) and `logs/math_gsm_17b_findings.md`
(1.7B + cross-arm). **Read those first** — they include claims that were tested and
withdrawn, which is most of the value.

---

## 2. Environment

Two conda envs, because vLLM and PEFT could not be co-installed cleanly here.

### `agentic_uq` — generation, embedding, analysis (Python 3.11)

| package | version |
|---|---|
| vllm | 0.22.1 |
| torch | 2.11.0+cu130 |
| transformers | 5.10.2 |
| numpy | 2.2.6 |
| scipy | 1.13.0 |
| matplotlib | 3.9.0 |
| huggingface_hub | 1.18.0 |

```bash
conda create -n agentic_uq python=3.11 -y && conda activate agentic_uq
pip install vllm==0.22.1 transformers==5.10.2 numpy==2.2.6 scipy==1.13.0 \
            matplotlib==3.9.0 huggingface_hub==1.18.0
pip install math-verify==0.9.0        # see the shim note below
```

### `qwen` — LoRA merging only (needs PEFT)

```bash
conda create -n qwen python=3.11 -y && conda activate qwen
pip install torch transformers peft==0.19.1 huggingface_hub safetensors
```

### The `outputs/mathverify_min` shim — DO NOT COPY IT

On this cluster `agentic_uq` had no `math_verify`, so it was vendored into
`outputs/mathverifylib/` and a symlink farm (`outputs/mathverify_min/`) exposed only the
pieces the env lacked. The full vendored tree shadows the env's own `regex`/`nltk`, which
surfaced as an **empty ANTLR version string and `math_verify` silently scoring every
completion 0.0** — the single worst bug of this study, because `math_reward` grades in a
subprocess that swallows exceptions as `0.0` and nothing raises.

**On a new machine: just `pip install math-verify==0.9.0` and drop both directories.**
Same for `outputs/peftlib` → `pip install peft==0.19.1`. If you must keep the shims, the
scripts expect `PYTHONPATH=outputs/mathverify_min:src`.

**Verify grading before trusting any number:**
```bash
python -c "from math_verify import parse, verify; print(verify(parse('72'), parse('72')))"   # True
```
A run where `prompt_pass_rate` is 0.000 for every dose means grading is broken, not that
the model is bad.

### Fonts (only if you regenerate the bar figure)

`fig5` asks for Arial. Real Arial was installed per-user, no root:
```bash
apt-get download cabextract && dpkg-deb -x cabextract_*.deb ./cabx
curl -sL -o arial32.exe https://downloads.sourceforge.net/corefonts/arial32.exe
./cabx/usr/bin/cabextract -d arialx arial32.exe && mkdir -p ~/.fonts && cp arialx/*.TTF ~/.fonts/
python -c "import matplotlib,pathlib;[f.unlink() for f in pathlib.Path(matplotlib.get_cachedir()).glob('fontlist-*.json')]"
```
Without it the font list falls back through Liberation Sans → DejaVu Sans automatically.

---

## 3. Where data lives, and how to move it

All paths resolve through `scripts/math_gsm/config.py`. **On a new machine set env vars,
do not edit files:**

```bash
export GSM_ARM=17b                     # 06b | 17b   -- which arm everything reads
export SFT2RL_DATA=/scratch/you/sft2rl  # each arm -> $SFT2RL_DATA/math-gsm-<arm>
# or per arm:
export SFT2RL_DATA_06B=/path/to/06b   SFT2RL_DATA_17B=/path/to/17b
python scripts/math_gsm/config.py      # prints what everything resolved to
```

**`GSM_ARM` matters more than it looks.** Both arms use identical dose names
(`ck11`…`ck228`) and identical JSON schema, so reading the wrong arm's tree **raises
nothing and yields plausible-but-wrong numbers**. Four such mix-ups were found during the
1.7B build (hardcoded 0.6B paths for the p00 anchor, for train/validation loss, for
`fit_alpha`'s targets, and in three `--gen` defaults). They are all routed through
`config.py` now; keep it that way.

### Tree layout per arm

```
$DATA/math-gsm-<arm>/
  base-model/          base weights (HF snapshot)
  adapters/ck<N>/      LoRA adapters staged from HF
  merged/ck<N>/        merged standalone models  (~3.4 GB each for 1.7B)
  meta/                seed1 metrics, for targets.py
  data/                probe sets (jsonl)
  gen/                 RL-data probe outputs      (seed1; seed2,3 under seed<N>/)
  gen_sft/             SFT-data probe outputs
  gen_eval/            eval-benchmark probe outputs  <- the pending experiment
  <corpus>/curves/     k-resolved uncertainty + alpha_fit.json
```

### In-repo (small, portable, already staged)

- `data/math_gsm_meta/`, `data/math_gsm17b_meta/` — all target metrics (~140 KB each).
  **The entire target-side analysis runs from these with no GPU.**
- Probe sets are in each arm's `data/`: `RL-data-64.jsonl`, `SFT-probe-64.jsonl`,
  `EVAL-probe-900.jsonl`, `EVAL-probe-300.jsonl`.

---

## 4. Pipeline, in order

Arm-agnostic; set `GSM_ARM` first. Every stage is **resumable** — the summary JSON is
written last and acts as the sentinel, so an interrupted dose is retried, not skipped.

```bash
# 0. targets only, no GPU -- sanity check the metrics staged correctly
python scripts/math_gsm/phase0.py

# 1. merge LoRA adapters -> standalone models  (CPU; env `qwen`)
for S in 1 2 3; do ARM=gsm8k-qwen3-17b SEED=$S JOBS=5 bash scripts/math_gsm/merge_all.sh; done
#    verify_merge.py gates each one: embed_tokens identical to base, lm_head materialised
#    and untied, runtime logits match base+adapter (KL <= 0.05). "RESULT: PASS" required.

# 2. generate  (GPU; env `agentic_uq`)
for S in 1 2 3; do for P in rl sft; do
  DATA_ROOT=$G GPUS="0 2 3" MEMUTIL=0.55 SEED=$S PROBE=$P bash scripts/math_gsm/run_probe_all.sh
done; done

# 3. embeddings -> npz sidecars (needed for UMPIRE/log-det only)
for S in 1 2 3; do for P in rl sft; do
  DATA_ROOT=$G SEED=$S PROBE=$P bash scripts/math_gsm/run_embed_all.sh
done; done

# 4. curves + alpha fit
python scripts/math_gsm/run_curves.py --gen $G/gen_sft
python scripts/math_gsm/fit_alpha.py  --gen $G/gen_sft

# 5. figures (2 target variants x 2 corpora)
python scripts/math_gsm/plots.py
```

`run_probe_all.sh` only claims GPUs already idle (<1000 MiB). **This is a shared cluster —
leave that check in.**

---

## 5. What has been run

### 0.6B — complete
3 seeds × 20 doses, both probe corpora, embeddings, curves, figures.
Results in `results_updated/`, findings in `logs/math_gsm_findings.md`.

### 1.7B — complete
61 merges (all verified), 122 generations, 122 embeddings, 122 curves, 6 alpha fits,
figures in `results_updated_17b/`. Findings in `logs/math_gsm_17b_findings.md`.

### Headline results

- The target is a **step, then a plateau**. ~80% of its range is spent in the first 3–4
  checkpoints; after that it is flat.
- **On the plateau, essentially nothing predicts** — on the 0.6B the three seeds disagree
  even on the *sign*. Everything that appears to work is a proxy for elapsed training
  steps, and the bare step counter is never beaten.
- The 1.7B plateau **declines** with more SFT — but **only on GSM8K**, which shares the SFT
  distribution. Remove GSM8K and it is flat, like the 0.6B.
- **GRPO on the raw 1.7B base makes it worse** (0.694 → 0.610), while on the 0.6B it helped
  a lot (0.263 → 0.418).
- `pass@64` and `validation_loss` never work in any arm or target.

### Methodology notes that cost real time

- **Uncertainty is reported as per-seed values + min–max + sign agreement + ANOVA**, not
  confidence intervals. Bootstrap CIs were added mid-study and then removed: this codebase
  is deliberately exact/closed-form (`"Everything here is EXACT, not resampled"`), and the
  per-seed view turned out to say it better anyway.
- `pass@k` at **k = n is degenerate**. `pass_at_k(n,c,k)` with n=k returns a *binary*
  per-prompt value — there is only one k-subset. All our n=64 runs therefore have a
  useless `pass@64`; `k <= n/2` is the honest ceiling. This is the motivation for the
  pending experiment below.

---

## 6. What is next

### 6a. The eval-benchmark probe (staged, not run — needs GPUs)

**Question.** Kang et al. (arXiv 2510.01624) report high Spearman for Pass@64. Their
appendix B.3 specifies Pass@64 in the *Evaluation* section with no dataset qualifier,
while the companion predictor is explicitly scoped ("generalization loss on the validation
set of the SFT data"). The natural reading is that their Pass@64 is computed on the **same
7 benchmarks they report post-RL on** — predictor and target sharing problems.

That matters because we measured the confound directly: post-SFT vs post-RL on identical
900 problems gives ρ = **+0.467**; on *disjoint* splits of the same benchmarks it falls to
**+0.073** and **+0.311**. Our probes use held-out RL/SFT prompts (disjoint from the eval
sets), and our pass@k has been weak throughout — possibly the honest version of their
experiment.

**The test.** Probe on the eval benchmarks themselves, changing nothing else.

- probe set: `$DATA/math-gsm-17b/data/EVAL-probe-300.jsonl` (100 per benchmark, seed 42,
  a strict subset of `EVAL-probe-900.jsonl`), prompt byte-identical to the eval harness
- **n = 256** so pass@k is genuinely subset-averaged for k ≤ 64 (fixes §5's degeneracy)
- embed only the first 64 samples/prompt — UMPIRE's ladder tops out at 64 anyway, and it
  cuts the embedding pass from ~57 h to ~14 h
- measured throughput at n=256 is ~48 gen/s/GPU (**3× better than n=64** — bigger batches
  fill the GPU), so 300 prompts × 61 doses ≈ **7 h on 4 GPUs**; the full 900 ≈ 21 h

```bash
export GSM_ARM=17b
# per dose, 1 GPU:
python scripts/probe_learnability.py $G/merged/ck125 $G/gen_eval/ck125.json \
  --n 256 --tp 1 --scorer gsm8k --source grade_eval \
  --val_dir $G/data/EVAL-probe-300.jsonl \
  --max_tokens 768 --max_prompt_tokens 512 --max_model_len 1536 \
  --gpu_mem_util 0.85 --logprobs_topk 20 --logprobs_store entropy \
  --save_text_per_prompt 0 --chunk_prompts 16
```
`run_probe_all.sh` needs a `PROBE=eval` branch adding (currently `rl`/`sft` only) —
one `if` alongside the existing two.

**Prediction to check:** if the confound explains their number, ρ for pass@k should jump
sharply versus our disjoint-corpus runs, with nothing changed but the prompt set. Split
pass@k by `benchmark` afterwards — each row carries it.

**Still unresolved:** the paper's text is genuinely ambiguous. Worth asking the author
directly which prompts Pass@64 is computed on.

### 6b. Smaller open items

- `logdet_term@k` is the **strongest 1.7B signal** (|ρ| ≈ 0.65 over 20 doses) and is
  **missing entirely from `fig2`'s row list**, so it does not appear in `rho_families.png`.
  Add it, then re-check §3/§4 of the 1.7B findings against it.
- 1.7B p00 figures now runnable (`base-RL-metrics.json` arrived late) — they currently skip.
- The 1.7B plateau is defined as `ck57+`, inherited from the 0.6B. `ck33+` is better
  justified for this arm (post-RL is at 99.2% of range by ck33) and gives 18 doses instead
  of 16. Numbers barely move; the ck33+ table is in the session log.
- The 0.6B log says p00 "lifts every signal" — true there, **false on the 1.7B**, where p00
  is an inversion point (lowest post-RL but *not* lowest post-SFT). Scope that claim.
- **RL seed replication is the binding limitation.** Every (dose, SFT-seed) cell has
  exactly one GRPO run, so RL noise is confounded with the SFT-seed term in every ANOVA.
  Until ~5 plateau checkpoints get 3–5 GRPO seeds each, "the plateau is flat" and "we
  cannot resolve the plateau" stay indistinguishable.

---

## 7. Gotchas that will bite you

| | |
|---|---|
| `GSM_ARM` unset | silently analyses the 0.6B while you think you are on the 1.7B — same dose names, no error |
| `pgrep -f "<script>.sh"` in a waiter | matches its **own** command line and loops forever. Hit three times |
| `cmd \| tail -N` on a long driver | buffers everything to the end; the log looks empty and the job looks dead |
| `ssh host "cmd"` | starts in `$HOME`, not the repo — `cd $REPO &&` inside the command string |
| hardcoded axis limits | tuned on the 0.6B, silently clip the 1.7B (dots vanish, rows render blank) |
| `curl -sf` | swallows HTTP errors; a 404 looks like "no network" |
| merged weights | ~3.4 GB each, 232 GB for the 1.7B's 61. Reproducible from adapters — safe to delete |
