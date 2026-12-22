#!/usr/bin/env python
"""Fit UMPIRE's alpha on the math-gsm axis, for both embedding variants.

    PYTHONPATH=src python scripts/math_gsm/fit_alpha.py --jobs 8

UMPIRE = logdet_term + alpha * quadratic_entropy. At alpha=1 the two terms sit on
unrelated scales -- uncertainty.py records the earlier measurement where full UMPIRE
scored rho -0.24, WORSE than its own quadratic term alone at -0.44, purely because the
log-det swamped the sum. alpha is the ratio of medians that puts them on a common scale.

TWO alphas, because the choice changes what a dose curve means:
  * per-dose -- each dose gets its own normaliser, so a curve along the dose axis partly
                tracks its own alpha rather than the model. Fine within a dose.
  * pooled   -- one alpha fitted over every dose's prompts, then FROZEN. This is the one
                to read a dose curve with, and the one make_matrix consumes.

Fitted on a dev split (default 10% of prompts): fitting on all prompts and then scoring
the same prompts is leakage.

Correlations are reported over the same four dose sets make_matrix uses, each properly
re-indexed to the doses that set contains -- not the whole dose vector against a shorter
target, which silently misaligns.
"""
from __future__ import annotations

import argparse, json, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from config import G  # arm-scoped; see scripts/math_gsm/config.py
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).parent))

VARIANTS = ("full_with_prompt", "final_with_prompt")
KS = (1, 2, 4, 8, 16, 32, 64)


def rows_for(dose: str, gen: str) -> dict:
    """Per-prompt umpire terms for one dose, both variants, every k. One parse."""
    from sft2rl.uncertainty import load_prompt_samples, load_embeddings, umpire, subsample
    g = Path(gen)
    comp = str(g / f"{dose}.json.completions.jsonl.gz")
    npz = g / f"{dose}.json.embeddings.npz"
    emb = {v: load_embeddings(str(npz), v) for v in VARIANTS}
    out = {v: {k: [] for k in KS} for v in VARIANTS}
    # embeddings_path="" (falsy, not None) suppresses by-name auto-discovery, which would
    # ask the npz for the default "full" variant that these files do not carry.
    for ps in load_prompt_samples(comp, embeddings_path=""):
        for v in VARIANTS:
            for s in ps.samples:
                # [] not None: umpire skips and counts an unembedded sample; None raises.
                s.embedding = emb[v].get((s.prompt_idx, s.sample_idx), [])
            for k in KS:
                sub = ps.samples if k >= len(ps.samples) else subsample(ps, k, seed=0)
                try:
                    r = umpire(sub, alpha=1.0)
                except Exception:                                # noqa: BLE001
                    continue
                out[v][k].append({"logdet_term": r["logdet_term"],
                                  "quadratic_entropy": r["quadratic_entropy"]})
    return {"dose": dose, "rows": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--dev_ratio", type=float, default=0.1)
    ap.add_argument("--gen", default=str(G / "gen"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gen = Path(args.gen)
    out = args.out or str(gen / "curves" / "alpha_fit.json")

    from sft2rl.uncertainty import fit_umpire_alpha
    from make_matrix import spearman
    from targets import load_targets, step_of

    _all, post_sft, post_rl = load_targets(include_p00=True)
    # Enumerate from the completions dumps, not gen/*.json: that glob also matches
    # analysis artefacts written into gen/ and would invent a dose.
    doses = sorted((p.name.split(".json")[0] for p in gen.glob("*.completions.jsonl.gz")),
                   key=step_of)
    sft = [d for d in doses if d != "p00" and d in post_rl]
    SETS = [("20 SFT", sft),
            ("20 SFT + p00", (["p00"] if "p00" in doses else []) + sft),
            ("19 SFT (no ck11)", [d for d in sft if d != "ck11"]),
            ("19 + p00 (no ck11)", (["p00"] if "p00" in doses else []) + [d for d in sft if d != "ck11"])]
    print(f"{len(doses)} doses x {len(VARIANTS)} variants x k in {KS}")

    per_dose = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(rows_for, d, str(gen)): d for d in doses}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); per_dose[r["dose"]] = r["rows"]
            print(f"  [{i}/{len(doses)}] {r['dose']}", flush=True)

    result = {"doses": doses, "dev_ratio": args.dev_ratio, "ks": list(KS),
              "target": "post_rl", "fits": {}}
    print(f"\n{'variant':20}{'k':>3}{'alpha_pool':>12}{'a=1':>9}{'pooled':>9}"
          f"{'perdose':>9}{'logdet':>9}{'quad':>9}   (rho vs post-RL, 20 SFT)")
    print("-" * 92)
    for v in VARIANTS:
        for k in KS:
            ok = lambda rs: [r for r in rs
                             if r["logdet_term"] is not None and r["quadratic_entropy"] is not None]
            pd_ok = {d: ok(per_dose[d][v][k]) for d in doses}
            n_tot = sum(len(per_dose[d][v][k]) for d in doses)
            n_use = sum(len(pd_ok[d]) for d in doses)
            if n_use < n_tot:
                print(f"  [{v}@{k}] {n_tot-n_use}/{n_tot} prompt-groups dropped "
                      f"(fewer than 2 embedded samples)")
            pooled_rows = [r for d in doses for r in pd_ok[d]]
            if not pooled_rows:
                continue
            a_pool = fit_umpire_alpha(pooled_rows, dev_ratio=args.dev_ratio)["alpha"]
            a_dose = {d: (fit_umpire_alpha(pd_ok[d], dev_ratio=args.dev_ratio)["alpha"]
                          if pd_ok[d] else float("nan")) for d in doses}
            mean = lambda xs: st.mean(xs) if xs else None
            series = {
                "umpire_alpha1":  {d: mean([r["logdet_term"] + r["quadratic_entropy"] for r in pd_ok[d]]) for d in doses},
                "umpire_pooled":  {d: mean([r["logdet_term"] + a_pool * r["quadratic_entropy"] for r in pd_ok[d]]) for d in doses},
                "umpire_perdose": {d: mean([r["logdet_term"] + a_dose[d] * r["quadratic_entropy"] for r in pd_ok[d]]) for d in doses},
                "logdet_term":    {d: mean([r["logdet_term"] for r in pd_ok[d]]) for d in doses},
                "quadratic_entropy": {d: mean([r["quadratic_entropy"] for r in pd_ok[d]]) for d in doses},
            }
            rho = {}
            for lab, use in SETS:
                keep = [d for d in use if series["umpire_pooled"].get(d) is not None]
                y = [post_rl[d] for d in keep]
                rho[lab] = {nm: spearman([s[d] for d in keep], y) for nm, s in series.items()}
            f = lambda x: "  n/a" if x is None else f"{x:+.3f}"
            r0 = rho["20 SFT"]
            print(f"{v:20}{k:>3}{a_pool:>12.4f}{f(r0['umpire_alpha1']):>9}"
                  f"{f(r0['umpire_pooled']):>9}{f(r0['umpire_perdose']):>9}"
                  f"{f(r0['logdet_term']):>9}{f(r0['quadratic_entropy']):>9}")
            result["fits"][f"{v}@{k}"] = {"alpha_pooled": a_pool, "alpha_per_dose": a_dose,
                                          **series, "rho": rho}
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
