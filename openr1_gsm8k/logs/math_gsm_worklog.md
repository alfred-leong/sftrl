# math-gsm — working log

**State as of 2026-09-07.** Arm `sft2rl/math-gsm` (private HF repo, Qwen3-0.6B-Base +
LoRA-on-lm_head SFT). Target: **post-RL**, the held-out benchmark of the GRPO policy
produced from each SFT checkpoint.

## BLOCKED: the bulk-data NFS share is unmounted

`/nfs_public` (server `maplecg-hamming`) is not mounted on **either laozi or nash**.
`~/maplecg_nfs_public` is a symlink to it, so every bulk-data path resolves to nothing.

- The server is healthy: ping 0.4 ms, `rpcinfo -t ... nfs` reports v3 and v4 ready.
- Kerberos ticket is valid to 10/07, but holds a service ticket for `nfs/maplecg-church`
  and **none for `nfs/maplecg-hamming`**.
- `/nfs_public` is a root-owned empty mountpoint, so nothing wrote into local disk.
- Fix needs root: `sudo mount /nfs_public` (it is in fstab). Admin was contacted.

Nothing is lost. Everything analytical lives on `/nfs_home` (church, still mounted).

## What survives the outage (repo, on church)

| path | what |
|---|---|
| `data/math_gsm_meta/` | **all target data**, 113 KB, staged from HF — RL/SFT metrics + manifests for seeds 1–3 plus the base control. Deliberately in-repo so target analysis never depends on the bulk share. |
| `results_updated/math_gsm_matrix.csv` | 78 metrics × 4 dose sets, Spearman + Pearson vs post-RL and post-SFT |
| `results_updated/math_gsm_targets.csv` | per-checkpoint post-SFT / post-RL / tokens_seen |
| `logs/math_gsm_findings.md` | generated findings (seed1 only; predates the 3-seed result) |
| `scripts/math_gsm/` | the whole pipeline, 10 files |
| `src/sft2rl/merge.py` | the author's version, adopted |

## On hamming, unreachable but intact

base model; adapters; **61 gate-verified merged checkpoints** (21 seed1 + 20 seed2 +
20 seed3); seed1 generations (64 prompts × 64 samples) with entropy sidecars and
embeddings; `gen/curves/` incl. `alpha_fit.json`; the author's `eval/` bundle.

**Resume point:** seed2/seed3 merges are done and verified (40/40). Their probe never
started. Restart at `SEED=2 bash scripts/math_gsm/run_probe_all.sh` on nash.

## Headline result: the best checkpoint is not identifiable, but the region is

Three SFT seeds on an identical schedule give 3 post-RL values per dose
(`scripts/math_gsm/seed_variance.py`, runs from the repo alone):

| | F | between-dose sd | within-dose sd | ratio |
|---|---|---|---|---|
| all 20 doses | 14.96 | 0.0228 | 0.0089 | 2.57 |
| excl ck11 | 6.30 | 0.0137 | 0.0083 | 1.65 |

- **The 3 seeds pick 3 different best checkpoints** — ck79, ck102, ck204. The 3-seed mean
  picks ck125. Top-5 span 0.0056 against a within-dose sd of 0.0089: mutually
  indistinguishable.
- **But the dose effect is real.** F(18,38)=6.30 excluding ck11. ck11–ck57 sit more than
  2 within-sd below the best; ck68–ck228 is a plateau.
- So the answerable question is **which region**, not which checkpoint. `terminated_frac`
  transitions 0.04 → 0.34 → 0.95 across ck45–ck68, exactly the region boundary.

**Correction to an earlier claim in this project:** post-RL was described as sitting below
the noise floor, comparing sd 0.0120 to a *theoretical* eval stderr of 0.0144. That
overstated the noise — all checkpoints share the same 900 eval problems, so most eval
error is common-mode and cancels in a comparison. The measured within-dose sd (0.0083) is
the right scale, and the dose effect clears it.

## Signals (seed1 only; the 3-seed rerun is the pending work)

Best |Spearman| vs post-RL over the 20 SFT checkpoints: `post-SFT benchmark` +0.524,
`umpire@2` −0.460, `tail_mass@2` −0.453, `terminated_frac` +0.432, `pass@1` +0.375.
All 68 signals pick checkpoints spanning 0.7500–0.7656 — a range of 1.1 eval stderr.

UMPIRE: α fitted per k, pooled and frozen (0 → 6.04 for k=1…64). **The quadratic term
alone matches or beats the composite at every k**, so the log-det subtracts signal at any
α. Small-k UMPIRE is estimator-sensitive: the 8-replicate and single-draw estimators agree
exactly at k=64 (no subsampling) but differ by 0.20 at k=2 — UMPIRE's best-looking number
is its least reproducible one. `final_with_prompt` is unusable: 74–96% of prompt-groups
had <2 embedded samples.

## Gotchas found (all cost real time)

- **`merge.py` untie guard read only `modules_to_save`**; these adapters put `lm_head` in
  `target_modules`, so it never fired. The author's own version clones the head *before*
  the merge — prevention, not detection. Adopted.
- **`math_reward` grades in a subprocess that swallows every exception as `0.0`.** A broken
  `math_verify` import scores every completion 0 without raising. Always test the scorer
  on known-good/bad pairs before a run.
- **The full `mathverifylib` shadows the env's `regex`/`nltk`**, surfacing as an empty
  ANTLR version string. `outputs/mathverify_min/` symlinks only what an env lacks; it needs
  the `.dist-info` dirs too or version checks read empty.
- **`vllm` in `qwen` is too old** for this model config (asserts on `rope_scaling`). Use
  `agentic_uq` (vllm 0.22.1). `qwen` is fine for CPU merges.
- **Correlation traps, both hit here:** ranks must average ties, *and* a relative-spread
  guard is needed — `logdet_term@1` is 5e-09 ± 2.5e-18 and evaded exact-tie detection,
  reporting ρ=+0.2666 for a constant column.
- **Verification thresholds:** absolute logit delta fails every correct bf16 merge (~1.1);
  exact argmax agreement fails at near-ties. Use KL plus argmax at decisive positions.
- **`pgrep -f <pattern>` matches your own shell** and kills the session (exit 144). Hit
  three times in this project. Exclude `$$`.
- **`gpu_memory_utilization` was hardcoded 0.9**, claiming 40 GB of an L40 for a 0.6B
  policy. Now `--gpu_mem_util`; runs use 0.35.
- **Check GPU idleness per lane, not once at startup.** A lane that starts on another
  user's GPU fails instantly and drains the queue without generating anything.

## Shared-machine rules

Only touch processes owned by `daohieu`; only claim GPUs reading ~0 MiB. Observed on
laozi: `tzetzun`, `niuxy`; on nash: `greglau`. Do not delete `~/.cache/huggingface`.

## Open items

- [ ] **RL-seed replication is still missing.** Every RL run is `-s1`: one GRPO run per
      checkpoint. The 3-seed spread above folds SFT-run, RL-run and eval noise together.
      Asked; not yet provided.
- [ ] seed2/seed3 probe + curves (merges done), then the real transfer test: does a signal
      that ranks well on seed1 rank well on seed2 and seed3?
- [ ] Rescore selection against the 3-seed mean target, and reframe from "pick the peak"
      to "detect the region onset".
- [ ] Eval reproduction on ck11 (target 0.5478) using the author's `eval/` bundle.
- [ ] Generalization loss on `SFT-data-64` — deferred by the user.
