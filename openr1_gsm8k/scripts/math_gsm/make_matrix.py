#!/usr/bin/env python
"""math-gsm results matrix: every probe/curve metric vs post-RL and post-SFT.

    PYTHONPATH=src python scripts/math_gsm/make_matrix.py

Reports each correlation over FOUR dose sets, because two points carry unusual weight
and which of them belongs in the analysis is a judgement call, not a default:

  20 SFT                 the 20 SFT checkpoints
  20 SFT + p00           adds raw Qwen3-0.6B-Base, which has a real RL run here. It sits
                         far outside the SFT cluster and carries ~0.82 of the leverage
                         in a linear fit, so a Pearson including it largely reports that
                         one point.
  19 SFT (no ck11)       ck11 is the first save (5.2% of tokens) and the low outlier on
                         both axes, 5.5 sd below the mean of the other 19.
  19 SFT + p00 (no ck11)

No thresholds and no verdicts are applied here -- the numbers are reported as measured.
Spearman and Pearson are both given because they disagree materially on this arm.
"""
from __future__ import annotations

import argparse, csv, glob, json, math, os, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from targets import load_targets, step_of

from config import G  # arm-scoped; see scripts/math_gsm/config.py
OUT = Path(__file__).resolve().parents[2] / "results_updated"
KS = ["1", "2", "4", "8", "16", "32", "64"]


def _rank(v):
    """Average ranks, so TIES get equal rank.

    Without this a constant column ranks 0,1,2,... in dose order and Spearman reports a
    strong correlation with anything monotone in training -- which is how mean_reward_std@1
    (identically 0: one sample per prompt has no spread) came out at +0.3925. With average
    ranks the column stays constant, pearson sees zero variance, and the cell is None.
    """
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        avg = (i + j) / 2.0
        for t in range(i, j + 1):
            r[o[t]] = avg
        i = j + 1
    return r


def _degenerate(v) -> bool:
    """True when a column carries no real signal, only floating-point noise.

    Exact equality is not enough. logdet_term@1 is 5.000e-09 on all 21 doses with an sd of
    2.5e-18 -- the last mantissa bits differ, so ties never fire and the ranks come out
    ordered by noise, which reported rho = +0.2666 for a column that is constant. Compare
    the spread against the column's own magnitude instead.
    """
    lo, hi = min(v), max(v)
    scale = max(abs(lo), abs(hi), 1e-300)
    # MEASURED here: logdet_term@1 spans 4.999999967e-09 to 4.999999976e-09, relative
    # spread 1.8e-09, while every column with real signal spans 0.42-1.5 relative
    # (tail_mass@2 0.92, umpire@2 1.50, terminated_frac 1.00). The threshold sits in
    # that seven-order gap, so it cannot swallow a live column.
    return (hi - lo) <= 1e-6 * scale


def pearson(a, b):
    if len(a) < 3: return None
    if _degenerate(a) or _degenerate(b): return None
    ma, mb = st.mean(a), st.mean(b)
    da = sum((p - ma) ** 2 for p in a); db = sum((q - mb) ** 2 for q in b)
    if da <= 0 or db <= 0: return None            # constant column -> undefined, not 0
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(da * db)


def spearman(a, b):
    if len(a) < 3 or _degenerate(a) or _degenerate(b): return None
    return pearson(_rank(a), _rank(b))


def collect(gen: Path) -> dict[str, dict[str, float]]:
    """dose -> {metric: value}."""
    out: dict[str, dict[str, float]] = {}
    for f in sorted(glob.glob(str(gen / "*.json"))):
        dose = os.path.basename(f)[:-5]
        if "." in dose:                            # skip *.json.completions etc
            continue
        j = json.load(open(f))
        m: dict[str, float] = {}
        for k in KS:
            if k in j.get("pass_at_k", {}): m[f"pass@{k}"] = j["pass_at_k"][k]
            bk = j.get("by_k", {}).get(k, {})
            for name in ("grad_available_frac", "learnable_band_frac", "mean_reward_std"):
                if name in bk: m[f"{name}@{k}"] = bk[name]
        for name in ("terminated_frac", "first_gen_nll", "first_gen_ppl",
                     "first_gen_mean_len", "prompt_pass_rate", "mean_reward_std",
                     "grad_available_frac", "learnable_band_frac"):
            if name in j: m[name] = j[name]
        cf = gen / "curves" / f"{dose}.curve.json"
        if cf.exists():
            c = json.load(open(cf))
            for k in KS:
                for name in ("token_entropy", "predictive_entropy", "tail_mass",
                             "logdet_term", "quadratic_entropy", "umpire"):
                    v = c.get(k, {}).get(name)
                    if v is not None: m[f"{name}@{k}"] = v
        out[dose] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=str(G / "gen"))
    ap.add_argument("--out", default=str(OUT / "math_gsm_matrix.csv"))
    a = ap.parse_args()

    _, ps, pr = load_targets(include_p00=True)
    per = collect(Path(a.gen))
    sft = sorted([d for d in per if d != "p00" and d in pr], key=step_of)
    SETS = [("20 SFT", sft),
            ("20 SFT + p00", (["p00"] if "p00" in per else []) + sft),
            ("19 SFT (no ck11)", [d for d in sft if d != "ck11"]),
            ("19 SFT + p00 (no ck11)", (["p00"] if "p00" in per else []) + [d for d in sft if d != "ck11"])]
    metrics = sorted({k for m in per.values() for k in m})

    rows = []
    for met in metrics:
        row = {"metric": met}
        for lab, use in SETS:
            keep = [d for d in use if met in per.get(d, {})]
            x = [per[d][met] for d in keep]
            for tgt, tname in ((pr, "postRL"), (ps, "postSFT")):
                y = [tgt[d] for d in keep]
                row[f"rho_{tname} [{lab}]"] = spearman(x, y)
                row[f"r_{tname} [{lab}]"] = pearson(x, y)
            row[f"n [{lab}]"] = len(keep)
        rows.append(row)

    fields = ["metric"] + [k for k in rows[0] if k != "metric"]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:+.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {a.out}  ({len(rows)} metrics x {len(SETS)} sets)")

    key = "rho_postRL [20 SFT]"
    rank = sorted((r for r in rows if r.get(key) is not None),
                  key=lambda r: -abs(r[key]))
    print(f"\nvs post-RL, ranked by |Spearman| on the 20 SFT checkpoints:")
    print(f"{'metric':30}{'rho[20]':>9}{'r[20]':>9}{'rho[+p00]':>11}{'rho[no ck11]':>14}")
    for r in rank[:22]:
        f = lambda v: f"{v:+.4f}" if isinstance(v, float) else "  n/a"
        print(f"{r['metric']:30}{f(r[key]):>9}{f(r['r_postRL [20 SFT]']):>9}"
              f"{f(r['rho_postRL [20 SFT + p00]']):>11}{f(r['rho_postRL [19 SFT (no ck11)]']):>14}")


if __name__ == "__main__":
    main()
