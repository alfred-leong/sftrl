"""Gated-signal score: does signal(x) x headroom(x) beat reward-variance or pass@k alone?

The candidate (user proposal, 2026-08-05):

    signal(x)   = 1 - p^G - (1-p)^G      # P(GRPO group of G is non-degenerate), G-aware
    headroom(x) = c - p                  # c = pass@k, k >> G: room a sharpening RL can take
    Score       = E_x[ signal(x) * headroom(x) ]

Both factors are necessary conditions, so the product is zero if either is: no gradient
means no learning, no headroom means nothing to learn. Variance-only predictors
(mean_reward_std, learnable_band_frac) drop the second factor; pass@k drops the first.

This scores it on the checkpoints already run -- Study C (IF, 9 doses) and Study D (math,
6 doses) -- against the post-RL endpoints in eval/stop-signal/panel.csv, alongside the
existing predictors so the comparison is like-for-like.

Three things this file is careful about, because they are where the metric can fool you:

 1. p and c are estimated from the SAME n=16 draws, so (c - p) is upward-biased exactly on
    the rare-success prompts that dominate the score. Both a plug-in and a Beta-posterior
    (Jeffreys) variant are computed; if they disagree, believe neither.
 2. At k = n the unbiased pass@k estimator collapses to 1[c >= 1], i.e. binary coverage.
    That is the honest ceiling of what n=16 supports; the posterior variant extrapolates
    to k=100 properly instead of pretending pass@16 is pass@100.
 3. signal_G(p) is a strictly monotone transform of p(1-p) on [0, 1/2] (both symmetric
    about 1/2, both increasing below it), so per-prompt the two rank prompts IDENTICALLY.
    G-awareness can only change the AGGREGATE, by reweighting the low-p tail. VAR_GATED is
    computed to isolate exactly how much of any gain comes from G-awareness vs the gate.

    python scripts/analyze_gated_signal.py            # writes eval/stop-signal/gated_signal.{csv,json}
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import statistics as st

ROOT = "/external2/alfred/sft2rl-transition-signal"
PANEL = f"{ROOT}/eval/stop-signal/panel.csv"
OUTDIR = f"{ROOT}/eval/stop-signal"
G = 8            # num_generations in every RL config for both studies
K_POST = 100     # posterior-predictive coverage horizon (matches Study E's pass@100 probe)

PROBE = {"IF": f"{ROOT}/eval/ifonly/learnability_probe",
         "MATH": f"{ROOT}/eval/math/learnability_probe"}


# ---------- per-prompt terms ----------
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021). At k=n this is exactly 1[c>=1]."""
    if n - c < k:
        return 1.0
    return 1.0 - math.exp(
        sum(math.log(n - c - i) - math.log(n - i) for i in range(k)))


def signal_G(p: float, g: int = G) -> float:
    """P(a group of g rollouts is not all-correct and not all-wrong)."""
    return 1.0 - p ** g - (1.0 - p) ** g


def _beta_moment_pow(a: float, b: float, m: int) -> float:
    """E[p^m] for p ~ Beta(a, b), computed as a ratio of rising factorials."""
    out = 1.0
    for i in range(m):
        out *= (a + i) / (a + b + i)
    return out


def posterior_terms(c: int, n: int, g: int = G, k: int = K_POST):
    """Jeffreys-posterior versions of p, signal and coverage for one prompt.

    Fixes the double-use of the same draws: coverage at k=100 is the posterior-predictive
    P(at least one success in k tries), not an extrapolation of the point estimate.
    """
    a, b = 0.5 + c, 0.5 + (n - c)
    p_mean = a / (a + b)
    sig = 1.0 - _beta_moment_pow(a, b, g) - _beta_moment_pow(b, a, g)   # E[p^g], E[(1-p)^g]
    cov = 1.0 - _beta_moment_pow(b, a, k)                              # E[(1-p)^k]
    return p_mean, sig, cov


# ---------- per-checkpoint aggregation ----------
def score_checkpoint(hist: list[float], n: int, cov_ref: list[float] | None = None) -> dict:
    """hist = per-prompt pass RATE over n samples -> every candidate aggregate.

    cov_ref, if given, is a DOSE-INDEPENDENT per-prompt solvability ceiling (1 if the
    prompt was ever solved at any dose of this case). It is the only headroom estimate
    here that is not a deterministic function of this checkpoint's own p_hat, so
    SCORE_REF is the one variant that is genuinely two-factor.
    """
    counts = [int(round(h * n)) for h in hist]
    N = len(counts)

    plug_sig, plug_head, plug_score, var_gated, var_only, cov_only = [], [], [], [], [], []
    post_sig, post_head, post_score = [], [], []
    for c in counts:
        p = c / n
        s = signal_G(p)
        cov = pass_at_k(n, c, n)          # = 1[c>=1] at k=n; the honest n=16 ceiling
        h = max(0.0, cov - p)
        plug_sig.append(s); plug_head.append(h); plug_score.append(s * h)
        # 4p(1-p) normalises variance to [0,1] so the gate is the only difference
        var_gated.append(4.0 * p * (1.0 - p) * h)
        var_only.append(4.0 * p * (1.0 - p))
        cov_only.append(cov)

        pm, ps, pc = posterior_terms(c, n)
        ph = max(0.0, pc - pm)
        post_sig.append(ps); post_head.append(ph); post_score.append(ps * ph)

    def m(v):
        return sum(v) / len(v)

    # off-policy headroom: ceiling from the pooled evidence across doses, so it does not
    # move with this checkpoint's own pass rate
    if cov_ref is not None:
        head_ref = [max(0.0, cr - c / n) for cr, c in zip(cov_ref, counts)]
        score_ref = [s * h for s, h in zip(plug_sig, head_ref)]
    else:
        head_ref = score_ref = [0.0] * N
    live = [s for s, c in zip(plug_sig, counts) if c > 0]

    # share of the score carried by prompts seen succeeding at most twice in 16 -- if this
    # is most of the mass, the metric is being driven by counts with huge relative error.
    tail = sum(sc for sc, c in zip(plug_score, counts) if 1 <= c <= 2)
    return {
        "n_prompts": N,
        "SIGNAL": m(plug_sig),
        "HEADROOM": m(plug_head),
        "SCORE": m(plug_score),
        "SCORE_post": m(post_score),
        "SIGNAL_post": m(post_sig),
        "HEADROOM_post": m(post_head),
        "SCORE_REF": m(score_ref),
        "HEADROOM_REF": m(head_ref),
        "SIGNAL_COND": (sum(live) / len(live)) if live else 0.0,
        "VAR_GATED": m(var_gated),
        "VAR_ONLY": m(var_only),
        "COV_ONLY": m(cov_only),
        "tail_mass_frac": (tail / sum(plug_score)) if sum(plug_score) else 0.0,
        "frac_dead": sum(1 for c in counts if c == 0) / N,
        "frac_solved": sum(1 for c in counts if c == n) / N,
    }


# ---------- stats ----------
def _rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            r[order[t]] = avg
        i = j + 1
    return r


def spearman(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return None, 0
    xs, ys = _rank([p[0] for p in pairs]), _rank([p[1] for p in pairs])
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    return (num / den if den else None), len(pairs)


def perm_p(x, y, iters_cap=200000):
    """Exact two-sided permutation p-value for Spearman when n! is small enough.

    With 6-9 doses an asymptotic p-value is meaningless, so enumerate instead.
    """
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return None
    n = len(pairs)
    if math.factorial(n) > iters_cap:
        return None
    obs, _ = spearman([p[0] for p in pairs], [p[1] for p in pairs])
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    hit = tot = 0
    for perm in itertools.permutations(ys):
        r, _ = spearman(xs, list(perm))
        tot += 1
        if r is not None and abs(r) >= abs(obs) - 1e-12:
            hit += 1
    return hit / tot


def main() -> None:
    panel = list(csv.DictReader(open(PANEL)))

    def f(row, key):
        v = row.get(key)
        return float(v) if v not in (None, "") else None

    # dose-independent solvability ceiling per case: solved at least once at ANY dose.
    # Uses 16 x n_doses samples per prompt, and the probe uses the same val prompt set in
    # the same order at every dose (asserted below), so index i means the same prompt.
    cov_refs = {}
    for case, pdir in PROBE.items():
        hs = [json.load(open(os.path.join(pdir, f)))["prompt_pass_hist"]
              for f in sorted(os.listdir(pdir))]
        assert len({len(h) for h in hs}) == 1, f"{case}: probe prompt sets differ across doses"
        cov_refs[case] = [1.0 if any(h[i] > 0 for h in hs) else 0.0 for i in range(len(hs[0]))]

    rows = []
    for r in panel:
        case, dose = r["case"], r["dose"]
        pf = os.path.join(PROBE[case], f"{dose}.json")
        if not os.path.exists(pf):
            print(f"  skip {case}/{dose}: no probe file")
            continue
        j = json.load(open(pf))
        hist, n = j.get("prompt_pass_hist"), j.get("n_samples_each")
        if not hist or not n:
            print(f"  skip {case}/{dose}: no per-prompt hist")
            continue
        rec = {"case": case, "dose": dose, "pct": int(r["pct"]), "n_samples": n}
        rec.update(score_checkpoint(hist, n, cov_refs[case]))
        rec["target_heldout"] = f(r, "target_heldout")
        rec["target_indist"] = f(r, "target_indist")
        rec["probe_pass_rate"] = f(r, "probe_pass_rate")
        rec["probe_reward_std"] = f(r, "probe_reward_std")
        rec["probe_passk"] = f(r, "probe_passk")
        rec["probe_learnable"] = f(r, "probe_learnable")
        # what RL actually MOVED in-distribution: post-RL eval reward minus the pre-RL
        # pass rate on the same val prompts. This is the quantity a headroom x signal
        # score should predict, more directly than the post-RL level.
        rec["target_delta"] = (
            None if rec["target_indist"] is None or rec["probe_pass_rate"] is None
            else rec["target_indist"] - rec["probe_pass_rate"])
        rows.append(rec)

    PREDS = ["SCORE", "SCORE_post", "SCORE_REF", "HEADROOM_REF", "SIGNAL_COND",
             "VAR_GATED", "SIGNAL", "HEADROOM",
             "VAR_ONLY", "COV_ONLY", "probe_reward_std", "probe_passk",
             "probe_learnable", "probe_pass_rate"]
    TARGETS = ["target_heldout", "target_indist", "target_delta"]

    report = {"G": G, "K_POST": K_POST, "rows": rows, "corr": {}}
    out = []
    # POOLED must not mix raw IFEval-accuracy with raw OlympiadBench-accuracy: a rank
    # correlation over the union would mostly be reading "IF sits lower than math". §E
    # normalises the target within case first; do the same (min-max to [0,1] per case).
    pooled = []
    for r in rows:
        rr = dict(r)
        for tgt in TARGETS:
            vals = [x[tgt] for x in rows if x["case"] == r["case"] and x[tgt] is not None]
            if r[tgt] is not None and len(vals) > 1 and max(vals) > min(vals):
                rr[tgt] = (r[tgt] - min(vals)) / (max(vals) - min(vals))
        pooled.append(rr)

    for case in ("IF", "MATH", "POOLED"):
        sub = pooled if case == "POOLED" else [r for r in rows if r["case"] == case]
        out.append("")
        out.append(f"===== {case}  (doses with a probe: {len(sub)}) =====")
        for tgt in TARGETS:
            ys = [r[tgt] for r in sub]
            if sum(1 for v in ys if v is not None) < 3:
                continue
            out.append(f"\n  vs {tgt}")
            out.append(f"    {'predictor':>18s} {'spearman':>9s} {'n':>3s} {'perm p':>8s}")
            scored = []
            for p in PREDS:
                rho, nn = spearman([r[p] for r in sub], ys)
                if rho is None:
                    continue
                pv = perm_p([r[p] for r in sub], ys)
                scored.append((abs(rho), rho, nn, pv, p))
                report["corr"].setdefault(case, {}).setdefault(tgt, {})[p] = {
                    "spearman": rho, "n": nn, "perm_p": pv}
            for _, rho, nn, pv, p in sorted(scored, reverse=True):
                ps = f"{pv:8.3f}" if pv is not None else "      --"
                out.append(f"    {p:>18s} {rho:+9.3f} {nn:>3d} {ps}")

    out.append("")
    out.append("===== per-dose values =====")
    hdr = (f"{'case':>5s} {'dose':>6s} {'SCORE':>8s} {'SCOREpo':>8s} {'SIGNAL':>7s} "
           f"{'HEADRM':>7s} {'VARonly':>8s} {'COVonly':>8s} {'dead':>6s} {'tail':>6s}")
    out.append(hdr)
    out.append("-" * len(hdr))
    for r in rows:
        out.append(f"{r['case']:>5s} {r['dose']:>6s} {r['SCORE']:8.4f} {r['SCORE_post']:8.4f} "
                   f"{r['SIGNAL']:7.4f} {r['HEADROOM']:7.4f} {r['VAR_ONLY']:8.4f} "
                   f"{r['COV_ONLY']:8.4f} {r['frac_dead']:6.3f} {r['tail_mass_frac']:6.3f}")
    out.append("")
    out.append("dead = frac of prompts with 0/16 correct (no signal, no measurable headroom)")
    out.append("tail = frac of SCORE carried by prompts with 1-2 correct out of 16, i.e. by")
    out.append("       counts whose relative standard error is ~70-100%")

    # ---- the algebra check: is Score really two-dimensional? ----
    # For fixed (n, k, G) both factors are deterministic functions of the SAME statistic
    # c/n, so the product is a fixed kernel phi(p_hat) applied to the pass-rate histogram
    # -- the same object every other member of this family is. Verified, not assumed.
    out.append("")
    out.append("===== is Score two-dimensional? (kernel check) =====")
    n0 = rows[0]["n_samples"]
    phi = [signal_G(c / n0) * max(0.0, pass_at_k(n0, c, n0) - c / n0) for c in range(n0 + 1)]
    worst = 0.0
    for r in rows:
        j = json.load(open(os.path.join(PROBE[r["case"]], f"{r['dose']}.json")))
        n = j["n_samples_each"]
        cs = [int(round(h * n)) for h in j["prompt_pass_hist"]]
        recon = sum(phi[c] for c in cs) / len(cs)
        worst = max(worst, abs(recon - r["SCORE"]))
    out.append(f"  max |SCORE - mean(phi(c/n))| over all {len(rows)} checkpoints = {worst:.2e}")
    out.append("  => Score carries NO information beyond the per-prompt pass-rate histogram;")
    out.append("     it is one kernel among several. What differs is only the kernel SHAPE:")
    out.append(f"    {'c/n':>6s} {'phi=SCORE':>10s} {'4p(1-p)':>9s} {'signal_G':>9s} {'1[0<p<1]':>9s}")
    for c in range(n0 + 1):
        p = c / n0
        out.append(f"    {p:6.3f} {phi[c]:10.4f} {4 * p * (1 - p):9.4f} "
                   f"{signal_G(p):9.4f} {float(0 < p < 1):9.4f}")
    # The gate annihilates exactly the region headroom is supposed to speak about:
    # signal_G(0) = 0, so ANY prompt the checkpoint never solves contributes 0 to the
    # product no matter how much headroom it has. Swapping the same-draws ceiling for a
    # dose-independent off-policy one (cov_ref) therefore cannot change the product at
    # all -- SCORE_REF is identically SCORE. Asserted, not argued.
    dref = max(abs(r["SCORE"] - r["SCORE_REF"]) for r in rows)
    out.append(f"  max |SCORE - SCORE_REF| = {dref:.2e}  (off-policy ceiling changes nothing:")
    out.append("   signal_G(0)=0 zeroes every unsolved prompt before headroom is consulted)")
    pk = max(range(n0 + 1), key=lambda c: phi[c])
    out.append(f"  phi peaks at p={pk / n0:.3f}; 4p(1-p) and signal_G both peak at p=0.500.")
    out.append("  The headroom factor's only effect is to tilt the kernel toward LOW p.")

    # ---- the decision-relevant test: it is a stopping rule, so score the stop ----
    out.append("")
    out.append("===== stopping-rule regret (argmax predictor -> RL outcome) =====")
    out.append("  'pick the dose maximising the predictor, then read off what RL achieved'")
    for case in ("IF", "MATH"):
        sub = [r for r in rows if r["case"] == case]
        for tgt in ("target_heldout", "target_indist"):
            avail = [r for r in sub if r[tgt] is not None]
            if len(avail) < 3:
                continue
            best, floor = max(r[tgt] for r in avail), min(r[tgt] for r in avail)
            span = best - floor
            out.append(f"\n  {case} / {tgt}   best={best:.4f} at "
                       f"{max(avail, key=lambda r: r[tgt])['dose']}  span={span:.4f}")
            out.append(f"    {'predictor':>18s} {'picks':>6s} {'achieved':>9s} {'regret':>8s} {'%span':>7s}")
            ranked = []
            for p in PREDS:
                # the pick may be a dose with no RL measurement; fall back to the nearest
                # measured dose by pct, which is how the rule would be used in practice
                pick = max(sub, key=lambda r: r[p])
                got = pick[tgt]
                note = ""
                if got is None:
                    near = min(avail, key=lambda r: abs(r["pct"] - pick["pct"]))
                    got, note = near[tgt], f"~{near['dose']}"
                ranked.append((best - got, pick["dose"] + note, got, p))
            for reg, dose, got, p in sorted(ranked):
                out.append(f"    {p:>18s} {dose:>6s} {got:9.4f} {reg:8.4f} "
                           f"{(100 * reg / span if span else 0):6.1f}%")

    text = "\n".join(out)
    print(text)
    os.makedirs(OUTDIR, exist_ok=True)
    with open(f"{OUTDIR}/gated_signal.json", "w") as fh:
        json.dump(report, fh, indent=2)
    with open(f"{OUTDIR}/gated_signal.txt", "w") as fh:
        fh.write(text + "\n")
    with open(f"{OUTDIR}/gated_signal.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWROTE {OUTDIR}/gated_signal.{{txt,json,csv}}")


if __name__ == "__main__":
    main()
