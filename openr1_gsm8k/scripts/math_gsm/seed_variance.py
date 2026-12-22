#!/usr/bin/env python
"""How much of post-RL is the checkpoint, and how much is the training run?

    python scripts/math_gsm/seed_variance.py

Three SFT seeds trained on the same schedule give 3 independent post-RL values at each of
the 20 dose points. That is a replication estimate we did not have before: the spread at a
fixed dose bounds how much of any signal-to-target correlation could be noise.

Reads data/math_gsm_meta/ (staged from HF, ~110 KB) so it runs without the bulk data share.

CAVEAT: this is SFT-seed replication, not RL-seed replication -- every RL run in the repo
still ends `-s1`, one GRPO run per checkpoint. The within-dose spread therefore folds SFT
run-to-run variation, RL run-to-run variation and eval noise together. It is an upper
bound on the RL-only noise and a lower bound on nothing.
"""
from __future__ import annotations

import json, math, statistics as st
from pathlib import Path

META = Path(__file__).resolve().parents[2] / "data" / "math_gsm_meta"
SEEDS = ("seed1", "seed2", "seed3")
# 3 benchmarks x 300 problems, unweighted mean, at the observed accuracy. This is the
# error on an ABSOLUTE score; checkpoints share the same 900 problems, so most of it is
# common-mode and cancels in a comparison -- which is why the measured within-dose sd
# below comes out smaller.
EVAL_SE = math.sqrt(3 * (0.75 * 0.25 / 300)) / 3


def mean_bench(e): return sum(b["value"] for b in e["benchmarks"].values()) / len(e["benchmarks"])


def load():
    pr, ps = {}, {}
    for s in SEEDS:
        rl = json.loads((META / f"{s}-RL-metrics.json").read_text())["held-out performance"]
        sf = json.loads((META / f"{s}-SFT-metrics.json").read_text())["held-out performance"]
        pr[s] = {e["sft_step"]: mean_bench(e) for e in rl.values()}
        ps[s] = {e["step"]: mean_bench(e) for e in sf.values()}
    return pr, ps


def anova(pr, steps):
    """One-way: dose as the factor, SFT seed as the replicate."""
    n = len(SEEDS)
    dose_mean = {s: st.mean([pr[q][s] for q in SEEDS]) for s in steps}
    grand = st.mean([pr[q][s] for s in steps for q in SEEDS])
    ssb = n * sum((dose_mean[s] - grand) ** 2 for s in steps)
    ssw = sum((pr[q][s] - dose_mean[s]) ** 2 for s in steps for q in SEEDS)
    dfb, dfw = len(steps) - 1, len(steps) * (n - 1)
    F = (ssb / dfb) / (ssw / dfw)
    between = st.stdev(list(dose_mean.values()))
    within = st.mean([st.stdev([pr[q][s] for q in SEEDS]) for s in steps])
    return F, dfb, dfw, between, within, dose_mean


def main() -> None:
    pr, ps = load()
    steps = sorted(set.intersection(*(set(pr[s]) for s in SEEDS)))
    print(f"{len(steps)} dose points x {len(SEEDS)} SFT seeds    "
          f"absolute eval stderr ~ {EVAL_SE:.4f}\n")
    print(f"{'ckpt':>7}" + "".join(f"{s:>9}" for s in SEEDS) + f"{'mean':>9}{'sd':>8}")
    print("-" * 57)
    for s in steps:
        v = [pr[q][s] for q in SEEDS]
        print(f"  ck{s:<5}" + "".join(f"{x:>9.4f}" for x in v)
              + f"{st.mean(v):>9.4f}{st.stdev(v):>8.4f}")

    print("\n=== variance decomposition ===")
    for lab, ss in (("all doses", steps), ("excl ck11", [s for s in steps if s != 11])):
        F, dfb, dfw, b, w, _ = anova(pr, ss)
        print(f"  {lab:11} F({dfb},{dfw}) = {F:6.2f}   between-dose sd {b:.4f}   "
              f"within-dose sd {w:.4f}   ratio {b/w:.2f}")
    print("\n  within-dose sd is the replication noise: the spread of post-RL at a FIXED\n"
          "  dose across independent SFT runs. A signal cannot resolve differences\n"
          "  smaller than this, however well it correlates.")

    print("\n=== is the best checkpoint identifiable? ===")
    for q in SEEDS:
        b = max(steps, key=lambda x: pr[q][x])
        print(f"  {q} picks ck{b:<5} ({pr[q][b]:.4f})")
    _, _, _, _, w, dm = anova(pr, steps)
    rank = sorted(steps, key=lambda x: -dm[x])
    print(f"  3-seed mean picks ck{rank[0]} ({dm[rank[0]]:.4f})")
    n_uniq = len({max(steps, key=lambda x: pr[q][x]) for q in SEEDS})
    print(f"  -> the {len(SEEDS)} seeds pick {n_uniq} different checkpoints")
    print(f"\n  top 5 by 3-seed mean (within-dose sd ~{w:.4f}):")
    for i, s in enumerate(rank[:5], 1):
        print(f"    {i}. ck{s:<5} {dm[s]:.4f} +/- {st.stdev([pr[q][s] for q in SEEDS]):.4f}")
    span = dm[rank[0]] - dm[rank[4]]
    print(f"  top-5 span {span:.4f} vs within-dose sd {w:.4f} "
          f"-> {'indistinguishable' if span < w else 'separable'}")

    print("\n=== where does the good region start? ===")
    lo = [s for s in steps if dm[s] < dm[rank[0]] - 2 * w]
    print(f"  doses more than 2 within-sd below the best: "
          f"{', '.join('ck%d' % s for s in lo) if lo else '(none)'}")
    hi = [s for s in steps if s not in lo]
    print(f"  remaining plateau: ck{min(hi)}..ck{max(hi)}  ({len(hi)} of {len(steps)} doses)")


if __name__ == "__main__":
    main()
