# Uncertainty side-channel — handoff for `src/sft2rl/uncertainty.py`

**Status:** the data layer (loading, joining, k-subsampling) is implemented and
tested; every metric function is a documented `NotImplementedError` skeleton for you
to fill in. Nothing in this file is imported by the running pipeline, so you cannot
break a sweep by editing it.

**Your deliverable:** implement the metric functions in `uncertainty.py` so that
`uncertainty_curve(completions_path)` returns k-resolved uncertainty numbers per SFT
dose, in the same `{str(k): {...}}` shape as `passk_math.pass_at_k_curve`, so the
existing results collector (`scripts/collect_openr1_results.py`) can pick them up.

---

## 1. Why this exists (project context in five sentences)

The repo studies the SFT→RL transition: Qwen3.5-4B is SFT'd to increasing "doses"
(p20…p100 = checkpoints along one training run), then each dose is RL'd with GRPO on
long-chain-of-thought math. **Study E** asks where along the dose axis pass@100
coverage of the RL training distribution develops, and whether that gates where GRPO
lands. The existing probe (`scripts/probe_learnability.py`) samples 100 completions
per prompt on a frozen 100-prompt math set, at the *exact* sampling parameters GRPO
uses (temperature 1.0, top_p 1.0, 8192 max tokens), and reports pass@k / reward_std /
grad_available at every GRPO-relevant group size k. Your job adds the **uncertainty
axis**: entropy-style metrics over those same samples, so we can say things like
"predictive entropy collapses at dose p60, before/after pass@k coverage appears."

Read in this order if you want the full picture: `logs/FINDINGS.md` (§E2 especially),
`logs/openr1/README.md`, `logs/openr1/frozen.md`.

---

## 2. What is already implemented (don't rewrite these)

In `uncertainty.py`:

| thing | what it does |
|---|---|
| `Sample`, `PromptSamples` | dataclasses for one completion / one prompt's group |
| `DEFAULT_UNC_DIR`, `dump_path()` | where the dumps live (the NFS share next to the repo checkout; `SFT2RL_UNC_DIR` overrides) and `dump_path("p60")` → that dose's file |
| `load_prompt_samples()` | streams the completions dump, lockstep-joins the logprobs dump; safe on a 10 GB file. Also joins the `.embeddings.npz` sidecar (`embedding_variant=` picks which vector) |
| `load_embeddings()` | `{(prompt_idx, sample_idx) -> vector}` from that sidecar |
| `subsample()` | deterministic k-subset per (prompt, k, seed, replicate) — for error bars |
| `tail_mass()` | probability mass missing from a top-k table — the honest error bar on any truncated-distribution entropy |
| `k_curve_from()` | the powers-of-two k ladder shared with `passk_math` |
| `spearman()`, `load_matrix()`, `matrix_row()`, `add_metric_rows()`, `compare_rows()` | report your metrics into the Study E results matrix and compare them with the existing ones (§6) |

Tests: `PYTHONPATH=src python tests/test_uncertainty.py`. The data layer and implemented
metrics are covered; each remaining skeleton metric has an "is-still-a-skeleton"
check that will start failing once you implement it — replace that check with a real
test of your estimator.

## 3. What you implement

All in `uncertainty.py`; implemented metrics have regression tests and the remaining
skeletons include design notes in their docstrings:

1. `mean_token_entropy(sample)` — token entropy from the top-k table, averaged
   over the scored generation steps.
2. `sequence_nll(sample)` — −log p(y|x) from `sampled_logprob`; match the
   `first_gen_nll` convention in `probe_learnability.py` so the two are comparable.
3. `predictive_entropy(samples)` — average `sequence_nll` over on-policy samples.
   Without length normalization this is a Monte-Carlo estimator of sequence entropy;
   the default length-normalized result is an equal-completion mean-token-NLL proxy.
4. `umpire(samples, alpha=...)` — embedding log-determinant (diversity) plus quadratic
   entropy (incoherence). Needs `Sample.embedding`, produced by
   **`scripts/embed_completions.py`** (vLLM cannot pool, so embeddings are a second
   read-only pass over the dumps; run it per dose, then `load_prompt_samples` joins the
   `.embeddings.npz` by name). It writes four variants — `final`, `full`,
   and each `_with_prompt` — and by default encodes with **that dose's own policy**,
   which means embeddings are NOT comparable across doses unless you pass the same
   `--policy` to every run. `--dry_run` verifies prompt alignment and prints the token
   bill without loading the model.
   Two numerical facts the docstring spells out: a collapsed kernel is clamped to the
   lowest log det k unit vectors admit (`log(k + jitter) + (k-1) log jitter`) instead of
   `fast_logdet`'s `-inf`, so `jitter` and k — not the data — set that floor and must be
   held fixed; and the incoherence term is only usable length-normalised, because the raw
   sequence probability underflows and pins the term at 1.0 at these completion lengths.
   `fit_umpire_alpha(rows)` fits alpha per dose as the reference does; fitting per dose
   makes the dose curve partly track its own normaliser, so freeze one alpha if you need
   doses to be comparable.
5. `semantic_entropy(samples)` — Kuhn et al. 2023; on math the interesting choice is
   cluster-by-answer vs cluster-by-reasoning. When clustering by answer, **reuse the
   symbolic equality in `src/sft2rl/rl/rewards/math_reward.py` (math-verify)**; do not
   invent a second notion of answer equality that can disagree with the reward.
6. `epistemic_aleatoric_split(samples_by_policy)` — ensemble over the dose axis
   (p20…p100 as the "ensemble"); state the correlated-ensemble caveat in any write-up.
7. `uncertainty_at_k(ps, k)` — your metrics at GRPO group size k via `subsample`
   replicates. **This is the shape the study reports in.** GRPO sees 8 or 16 samples,
   never 100; a metric quoted only at k=100 describes a regime that never occurs in
   training (`grad_available` is 0.535 at k=8 vs 0.850 at k=100 on the same samples).
8. `uncertainty_curve(completions_path)` — whole-dose entry point, mean over prompts
   per k, returning `{str(k): {...}}`.

Hard conventions (violating these makes results un-mergeable with the study):

- **Natural log / nats** throughout (vLLM logprobs are in nats).
- Every metric returns a **dict carrying its own diagnostics** (tail mass, n usable
  samples/positions, which estimator) — never a bare float.
- **Raise on unusable input**; never return a plausible number silently.
- A missing logprob is `None`, never `0.0` (0.0 means probability 1).
- Model to imitate: `group_metrics` in `src/sft2rl/passk_math.py` — closed forms
  where they exist, honestly-labelled estimators where they don't.

---

## 4. The data you work against

### Format

One probe run per (dose, arm) writes three files next to each other:

```
<name>.json                          # summary: pass@k, reward_std, grad_available, first_gen_nll, by_k
<name>.json.completions.jsonl.gz     # one record per (prompt_idx, sample_idx): score, finish_reason, n_tokens, text*
<name>.json.logprobs.jsonl.gz        # same keying: token_ids, sampled_logprob, topk_ids, topk_logprobs
<name>.json.embeddings.npz           # written later by scripts/embed_completions.py, NOT by the probe
```

*`text` is kept only for the first `--save_text_per_prompt` sample indices.

Both `.jsonl.gz` files are grouped by ascending `prompt_idx` — that ordering is what
lets `load_prompt_samples` stream-join them without an index. First record of each is
a `_meta` row with the run parameters.

**Raw logits are not storable** (100×100×~6k tokens × 151,936 vocab ≈ 18 PB/dose), so
the side-channel stores **top-k logprobs** (k = `--logprobs_topk`, we use 20 ≈ 5–6 GB
per dose gzipped). Consequences:

- Any entropy from a top-k table is a **lower bound**; report `tail_mass()` next to
  every estimate.
- Sampling is temperature 1.0 / top_p 1.0, so these are the model's true logprobs —
  and this is exactly why the sampling params must never be changed for an
  uncertainty run: the probe is a proxy for the GRPO rollout distribution.

### What already exists

**All six n=100 uncertainty dumps are generated** (2026-08-11) and live in
`$ROOT/eval/openr1/unc/`: `p00-n100.json` and `bs128head-{p20,p40,p60,p80,p100}-n100.json`
plus their `.completions.jsonl.gz` / `.logprobs.jsonl.gz` sidecars. You should not
need to generate anything — the commands below are for reference / regeneration only.

(The older Study E dumps in `eval/openr1/passk/` have no logprobs and text for only
2 samples/prompt — ignore them except for sanity-checking the loader.)

To regenerate a dose from scratch:

```bash
python scripts/probe_learnability.py \
    $ROOT/merged/openr1-bs128head-p100 \
    $ROOT/eval/openr1/unc/bs128head-p100.json \
    --n 100 --tp 1 --scorer math --source math_dapo_proc \
    --val_dir $ROOT/rl_data-openr1/passk_probe \
    --max_tokens 8192 --max_prompt_tokens 768 --max_model_len 9216 \
    --logprobs_topk 20 --save_text_per_prompt 100 --chunk_prompts 20
```

- `--chunk_prompts 20`: generate 20 prompts per vLLM call and stream logprobs to
  disk between chunks. Without it, one dose buffers ~200–350 GB of logprob objects
  in host RAM (this thrashed the box on 2026-08-10). Sampling is unaffected.

- `--save_text_per_prompt 100`: answer clustering needs text for *all* samples.
- **Output must go to `eval/openr1/unc/`, never `eval/openr1/passk/`** — the summary
  JSON is the sweep's resume sentinel; landing one in `passk/` makes the chain skip
  that dose forever.
- Cost ≈ 3.2 GPU-h per dose at n=100 on one H200. `--n 32` (~1 h) is enough to
  develop against; the k-curve just stops at 32.
- These are *not* the same samples as the old pass@k run (no seed). Compare against
  the summary JSON **this** run writes — it recomputes pass@k on exactly the samples
  the logprobs describe.

---

## 5. Setup

### Path A — CPU-only, against provided dumps (recommended to start)

The data layer and all metrics run on CPU; no GPU, no vLLM, no torch needed.

```bash
git clone <repo-url> sft2rl-transition-signal && cd sft2rl-transition-signal
python -m venv .venv && source .venv/bin/activate   # python >= 3.12
pip install math-verify==0.9.0 sympy                # only non-stdlib deps you need
export PYTHONPATH=$PWD/src

python tests/test_uncertainty.py                    # should pass before you touch anything
```

If the maplecg NFS share is mounted next to your repo checkout (the lab-box
layout: `~/maplecg_nfs_public` beside `~/sft2rl-transition-signal`), the dumps are
found automatically:

```python
from sft2rl.uncertainty import dump_path, load_prompt_samples
for ps in load_prompt_samples(dump_path("p60")):   # or "p00", "p20", ... "p100"
    ...  # logprobs file is auto-discovered next to the completions file
```

If your copy of the dumps lives elsewhere, `export SFT2RL_UNC_DIR=/path/to/unc`
(or pass any explicit path to `load_prompt_samples`).

Note `math_reward.py` scores each completion in a `python -c` subprocess — so the
interpreter on `PATH` inside your venv must also have `math-verify` installed (a venv
handles this; a bare system python does not).

### Path B — generating your own dumps (needs a GPU box)

Use the `sft2rl-rl` conda env (`envs/rl.lock.txt`; vLLM + flashinfer + math-verify):

```bash
export PATH="/home/alfred/miniconda3/envs/sft2rl-rl/bin:$PATH"
export PYTHONPATH=$REPO/src TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=<one free gpu>
```

then use the ready-made wrapper `scripts/run_openr1_unc.sh` (resumable, one vLLM
process per dose, correct output paths):

```bash
GPUS=<free gpu> N=32 DOSES=p100 bash scripts/run_openr1_unc.sh   # dev dump, ~1 h
GPUS=<free gpu> bash scripts/run_openr1_unc.sh                    # all 6 doses at n=100
```

One dose fits on one GPU (`--tp 1`, max_model_len 9216).

### Inputs you need (ask Alfred if you don't have them)

| artifact | path on the GPU box | size | needed for |
|---|---|---|---|
| Uncertainty dumps (all six doses, n=100) | `$ROOT/eval/openr1/unc/` | ~5–6 GB/dose (top-20 logprobs), ~45 MB/dose completions | Path A — everything |

A copy of the dumps is published for pulling at
`/home/alfred/maplecg_nfs_public/alfred/sft2rl-transition-signal/unc/` (the
`maplecg-hamming` NFS share, mounted as `/nfs_public` — visible from any lab box
that mounts it). If you only want to get started, the six `*.completions.jsonl.gz`
files (~320 MB total) are enough for the answer-clustering metrics; the logprobs
files are needed for the entropy metrics.
| Frozen 100-prompt probe set | `$ROOT/rl_data-openr1/passk_probe` | 124 KB | Path B generation only |
| Merged policy checkpoints | `$ROOT/merged/openr1-{bs128,bs128head}-p{20..100}`, `openr1-p00` | 8.3 GB each | Path B generation only |
| Existing no-logprob dumps (optional) | `$ROOT/eval/openr1/passk/*.completions.jsonl.gz` | ~MBs | sanity-checking the loader |

(`ROOT=/external2/alfred/sft2rl-transition-signal`, `REPO=~/sft2rl-transition-signal`.)

---

## 6. Reporting: joining the Study E results matrix

`results_updated/full_post_sft_metrics.csv` is the study's full results table — every
pre-RL probe metric and post-RL outcome × the six checkpoints, one row per metric
with columns `section, metric, p00…p100, rho_vs_bench`. It is generated by
`scripts/make_study_e_matrix.py` (a faithful copy of the "Full matrix" table on
the Study E tab of the results artifact). `rho_vs_bench` is the tie-aware Spearman
of that row against the study's headline outcome — the sample-weighted mean of the
five held-out benchmarks after RL (the row flagged "the ρ target").

Your metrics report into this table with helpers that are already implemented in
`uncertainty.py`:

```python
from sft2rl.uncertainty import add_metric_rows, compare_rows, dump_path, uncertainty_curve

# one uncertainty_curve() per dose -> per-dose values at each k. Flat scalars per k
# (emit_by_k writes by_k[k][metric] into a CSV cell); the replicate spread is <metric>_std.
# scripts/uncertainty/run_curves.py does all of this, including the compare_rows below.
curves = {d: uncertainty_curve(dump_path(d)) for d in
          ["p00", "p20", "p40", "p60", "p80", "p100"]}

# add rows (values ordered p00..p100; None renders as '—'); the rho column is
# computed for you against the target row already in the CSV. Re-running
# replaces rows with the same name, so this is idempotent.
add_metric_rows(
    {f"predictive_entropy@{k}":
         [curves[d][str(k)]["predictive_entropy"] for d in
          ["p00", "p20", "p40", "p60", "p80", "p100"]]
     for k in (8, 16, 100)},
    section="Uncertainty side-channel — predictive entropy (nats, top-20 lower bound)")

# then the cheap first question: does the new metric carry information the
# existing ones don't, or does it rank-duplicate them across the dose axis?
compare_rows("predictive_entropy@8", "signal@8")     # -> {"spearman": ..., "n_pairs": ...}
compare_rows("predictive_entropy@8",
             "5-benchmark weighted mean (w = problem counts; the ρ target)")
```

Conventions for your rows: name them `metric@k` to match the table; put each
metric family in its own `section` naming the units and the top-k caveat; and
remember n=6 doses (5 where p00 is `—`), so any ρ is descriptive, not
inferential. If the table ever needs regenerating from scratch, rerun
`scripts/make_study_e_matrix.py` and then your `add_metric_rows()` calls (the
generator overwrites the file).

## 7. Definition of done

**Status and every open item: `logs/uncertainty_findings.md`.**


1. All eight functions implemented, skeleton checks in `tests/test_uncertainty.py`
   replaced with real estimator tests (include at least one hand-computable case,
   e.g. a uniform top-k table whose entropy is log k).
2. `uncertainty_curve()` runs end-to-end on one dose's dump and returns the
   `{str(k): {...}}` shape; confirm `scripts/collect_openr1_results.py` can ingest it.
3. Every entropy that came from a top-k table is reported with its mean tail mass.
4. Decisions the docstrings flag as open (renormalise-vs-not, unanswerable-sample
   bucket, answer-vs-reasoning clustering) are made **and written down** in the
   docstring or a short note in `logs/` — the choice moves the numbers. 
5. Your headline metrics are rows in `results_updated/full_post_sft_metrics.csv` (via
   `add_metric_rows()`, §6), with a one-line `compare_rows()` verdict per family:
   which existing probe metric it tracks most closely, and its ρ against the
   benchmark target.
