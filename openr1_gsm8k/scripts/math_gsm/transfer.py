#!/usr/bin/env python
"""Does a signal that ranks well on one SFT seed rank well on the others?

    PYTHONPATH=src python scripts/math_gsm/transfer.py

This is the test the three SFT seeds exist for. A correlation measured on one seed can be
a property of that training run rather than of the signal; only replication separates them.
The openr1 arm failed exactly here -- signals with rho +0.46 on one arm scored +0.03 on
another -- so it is the first thing to check, not the last.

Reports per signal:
  rho_s1/s2/s3   Spearman vs that seed's own post-RL, over its own 20 checkpoints
  min|rho|       the weakest of the three -- a signal is only as good as its worst seed
  sign           whether all three agree in direction
  rho_avg        plain mean of the three per-seed correlations
  rho_fz         Fisher-z mean: average atanh(rho), then tanh back. The principled way
                 to average correlations (rho is not additive near +-1); at these
                 magnitudes it agrees with the plain mean to ~0.001.
  rho_pool       signal averaged over seeds, correlated with the seed-averaged target.
                 NOT a mean of the three rhos and usually weaker than all of them:
                 averaging the raw signal discards each seed's own signal-to-target
                 pairing before correlating. Kept because the selection column pools
                 the seeds the same way, so this is the correlation matching the pick.
  rho_rank       same, but averaging each seed's RANKS rather than its raw values --
                 immune to per-seed offset/scale differences, which is what makes
                 rho_pool sag for some signals.
  pick / rank    the checkpoint argmax/argmin selects, scored on the mean target

Targets come from data/math_gsm_meta/ (in-repo); signals from each seed's gen/ tree.
"""
from __future__ import annotations

import json, math, statistics as st, sys

def _fisher_mean(rs):
    """tanh(mean(atanh(r))) -- guarded against |r| = 1."""
    z = [0.5 * math.log((1 + min(max(r, -0.999999), 0.999999))
                        / (1 - min(max(r, -0.999999), 0.999999))) for r in rs]
    m = st.mean(z)
    return (math.exp(2 * m) - 1) / (math.exp(2 * m) + 1)


def _ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for t in range(i, j + 1): r[o[t]] = (i + j) / 2.0
        i = j + 1
    return r
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_matrix import collect, spearman

from config import ARM, G, META, SEEDS  # noqa: F401  (single source of truth)
SEEDS = ("seed1", "seed2", "seed3")
MAXIMISE = ("pass@", "grad_available", "mean_reward_std", "learnable_band",
            "terminated_frac", "prompt_pass_rate", "post-SFT")


def direction(name): return "max" if any(t in name for t in MAXIMISE) else "min"


def targets(exclude=()):
    """post-SFT / post-RL per seed. `exclude` drops named benchmarks from the mean.

    GSM8K test is the same distribution as the SFT training and validation splits, so
    including it lets any SFT-derived signal score partly by distributional overlap
    rather than by predicting RL. exclude=("grade_gsm8k",) leaves SVAMP + MultiArith.
    """
    def m(e):
        v = [b["value"] for n, b in e["benchmarks"].items() if n not in exclude]
        return sum(v) / len(v)
    pr, ps = {}, {}
    for s in SEEDS:
        rl = json.loads((META / f"{s}-RL-metrics.json").read_text())["held-out performance"]
        sf = json.loads((META / f"{s}-SFT-metrics.json").read_text())["held-out performance"]
        pr[s] = {f"ck{e['sft_step']}": m(e) for e in rl.values()}
        ps[s] = {f"ck{e['step']}": m(e) for e in sf.values()}
    return pr, ps


def main() -> None:
    pr, ps = targets()
    gen = {"seed1": G / "gen", "seed2": G / "seed2/gen", "seed3": G / "seed3/gen"}
    per = {}
    for s in SEEDS:
        if not gen[s].exists():
            print(f"  {s}: no gen dir yet -- run the probe first"); return
        per[s] = collect(gen[s])
        per[s].pop("p00", None)                       # p00 is shared, not per-seed
    doses = sorted(set.intersection(*(set(per[s]) & set(pr[s]) for s in SEEDS)),
                   key=lambda d: int(d[2:]))
    n_have = {s: len(per[s]) for s in SEEDS}
    print(f"doses common to all 3 seeds: {len(doses)}   (collected: "
          f"{', '.join(f'{s} {n_have[s]}' for s in SEEDS)})\n")
    if len(doses) < 10:
        print("  too few common doses; probe still running?"); return

    mean_t = {d: st.mean([pr[s][d] for s in SEEDS]) for d in doses}
    within = st.mean([st.stdev([pr[s][d] for s in SEEDS]) for d in doses])
    order = sorted(doses, key=lambda d: -mean_t[d])

    names = sorted({k for s in SEEDS for v in per[s].values() for k in v}) + ["post-SFT benchmark"]
    rows = []
    for nm in names:
        ser = {s: (ps[s] if nm == "post-SFT benchmark"
                   else {d: per[s][d].get(nm) for d in doses}) for s in SEEDS}
        if any(any(ser[s].get(d) is None for d in doses) for s in SEEDS):
            continue
        rhos = [spearman([ser[s][d] for d in doses], [pr[s][d] for d in doses]) for s in SEEDS]
        if any(r is None for r in rhos):
            continue
        # signal averaged over seeds, against the seed-averaged target
        avg = {d: st.mean([ser[s][d] for s in SEEDS]) for d in doses}
        rpool = spearman([avg[d] for d in doses], [mean_t[d] for d in doses])
        ravg = st.mean(rhos)
        rfz = _fisher_mean(rhos)
        rk = {s: dict(zip(doses, _ranks([ser[s][d] for d in doses]))) for s in SEEDS}
        rankavg = {d: st.mean([rk[s][d] for s in SEEDS]) for d in doses}
        rrank = spearman([rankavg[d] for d in doses], [mean_t[d] for d in doses])
        d_ = direction(nm)
        pick = (max if d_ == "max" else min)(doses, key=lambda d: avg[d])
        rows.append((nm, rhos, ravg, rfz, rpool, rrank, pick, mean_t[pick],
                     order.index(pick) + 1))

    rows.sort(key=lambda r: -abs(r[2]))          # by the plain mean
    print(f"{'signal':24}{'s1':>8}{'s2':>8}{'s3':>8} |{'mean':>8}{'fisher':>8}"
          f"{'pool':>8}{'rank':>8}{'min|r|':>8} |{'picks':>8}{'rk':>4}{'sd':>7}")
    print("-" * 111)
    for nm, rhos, ravg, rfz, rpool, rrank, pick, v, rk in rows[:22]:
        print(f"{nm:24}{rhos[0]:>+8.3f}{rhos[1]:>+8.3f}{rhos[2]:>+8.3f} |"
              f"{ravg:>+8.3f}{rfz:>+8.3f}{rpool:>+8.3f}{rrank:>+8.3f}"
              f"{min(abs(r) for r in rhos):>8.3f} |{pick:>8}{rk:>4}"
              f"{(v - mean_t[order[0]]) / within:>7.2f}")
    print("-" * 111)
    print(f"oracle on the 3-seed mean: {order[0]} ({mean_t[order[0]]:.4f});  "
          f"last checkpoint {doses[-1]} ({mean_t[doses[-1]]:.4f}, rank {order.index(doses[-1])+1})")
    print(f"within-dose sd {within:.4f} -- a rank difference worth less than this is noise")
    n_agree = sum(1 for r in rows if len({x > 0 for x in r[1]}) == 1)
    print(f"\nsign agreement across all 3 seeds: {n_agree}/{len(rows)} signals")
    if rows:
        best = max(rows, key=lambda r: min(abs(x) for x in r[1]))
        print(f"strongest worst-case signal: {best[0]}  min|rho| = "
              f"{min(abs(x) for x in best[1]):.3f}  (per seed "
              f"{', '.join(f'{x:+.3f}' for x in best[1])})")


if __name__ == "__main__":
    main()
