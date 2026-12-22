#!/usr/bin/env python3
"""Write results_updated/full_post_sft_metrics.csv -- the Study E "full matrix" table.

This reproduces, row for row and cell for cell, the E6 "Full matrix -- all pre-RL
and post-RL metrics x six checkpoints" table on the Study E tab of the results
artifact (SFT->RL Learnability Probe). The numbers are transcribed from the
artifact's data arrays (2026-08-11 state: probe + GRPO + held-out benchmarks,
seed 1); the derived rows (weighted means, RL-SFT delta, the rho column) are
recomputed here with the same algorithms the page uses.

The CSV is the merge target for the uncertainty side-channel: collaborators add
entropy rows with sft2rl.uncertainty.add_metric_rows(), which appends rows in
this exact format and computes the same rho-vs-benchmark column. Regenerating
this file OVERWRITES it -- rerun add_metric_rows() afterwards to restore any
side-channel rows.

    PYTHONPATH=src python scripts/make_study_e_matrix.py
"""
from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from sft2rl.uncertainty import STUDY_E_MATRIX, spearman  # noqa: E402

DOSES = ["p00", "p20", "p40", "p60", "p80", "p100"]

# ---- data as shown on the Study E tab (seed-1, 2026-08-11) -------------------
PCT = ["0.0", "18.3", "41.1", "59.2", "81.8", "100"]          # actual % of SFT tokens
TOK = ["0", "70.6", "158.4", "228.0", "315.4", "385.5"]       # M tokens seen
STEP = ["0", "128", "290", "419", "580", "709"]               # optimizer step
VLOSS = ["—", "0.425", "0.409", "0.404", "0.403", "0.402"]  # SFT val loss (p00: no SFT)

K = [1, 2, 4, 8, 16, 32, 64, 100]
# probe pass@k / signal@k / reward_std@k: rows = dose, cols = K
PASSK = [
    [.0752, .1382, .2372, .3687, .5085, .6232, .7004, .7400],   # p00
    [.3631, .4789, .5767, .6597, .7327, .7979, .8528, .8800],   # p20
    [.3774, .4875, .5791, .6540, .7214, .7802, .8244, .8400],   # p40
    [.3789, .4868, .5790, .6569, .7244, .7816, .8285, .8600],   # p60
    [.3799, .4875, .5790, .6573, .7273, .7894, .8353, .8600],   # p80
    [.3890, .4995, .5904, .6654, .7332, .7930, .8408, .8700]]   # p100
SIGK = [
    [0, .1259, .2366, .3687, .5085, .6232, .7004, .7400],
    [0, .2315, .4213, .5749, .6958, .7879, .8522, .8800],
    [0, .2203, .3994, .5366, .6449, .7329, .8011, .8300],
    [0, .2159, .3926, .5346, .6469, .7342, .8009, .8400],
    [0, .2153, .3917, .5346, .6497, .7438, .8143, .8500],
    [0, .2211, .4013, .5429, .6563, .7476, .8147, .8500]]
RSTDK = [
    [0, .0630, .1055, .1406, .1680, .1859, .1961, .2001],
    [0, .1158, .1908, .2381, .2669, .2839, .2934, .2970],
    [0, .1101, .1812, .2244, .2505, .2664, .2757, .2793],
    [0, .1079, .1779, .2217, .2484, .2644, .2736, .2776],
    [0, .1076, .1774, .2214, .2485, .2651, .2748, .2787],
    [0, .1105, .1820, .2261, .2530, .2694, .2789, .2827]]
# single-draw ("first-k") variants: first k samples only, nested prefixes
F_PASSK = [
    [.09, .16, .26, .38, .46, .60, .74, .76],
    [.39, .46, .52, .61, .71, .79, .84, .88],
    [.39, .47, .59, .69, .76, .78, .83, .84],
    [.48, .56, .60, .66, .72, .77, .82, .86],
    [.40, .50, .57, .69, .73, .76, .82, .86],
    [.36, .42, .55, .62, .74, .82, .83, .87]]
F_SIGK = [
    [0, .15, .26, .38, .46, .60, .74, .76],
    [0, .22, .37, .53, .70, .79, .84, .88],
    [0, .16, .39, .55, .67, .73, .81, .83],
    [0, .19, .38, .53, .63, .72, .79, .84],
    [0, .22, .40, .59, .65, .74, .81, .85],
    [0, .15, .37, .49, .68, .80, .81, .85]]
F_RSTDK = [
    [0, .075, .115, .143, .161, .180, .197, .199],
    [0, .110, .169, .222, .267, .281, .291, .297],
    [0, .080, .177, .230, .257, .266, .275, .279],
    [0, .095, .171, .216, .245, .262, .272, .278],
    [0, .110, .183, .237, .253, .268, .274, .279],
    [0, .075, .166, .205, .254, .283, .281, .283]]

TERM = [.0001, .4814, .4482, .4198, .4085, .4134]
GLEN = ["8192", "6027", "6164", "6265", "6386", "6795"]
SCORE_STOPPED = ["—", "0.667", "0.739", "0.777", "0.790", "0.792"]
SCORE_CAPPED = ["0.075", "0.081", "0.083", "0.091", "0.097", "0.105"]
MED_STOPPED_LEN = ["—", "3479", "3664", "3788", "4162", "4211"]
NLL = [1.872, .556, .521, .516, .576, .525]
NLLW = [1.872, .569, .548, .538, .542, .542]
INVPPL = [.154, .573, .594, .597, .562, .592]

# held-out benchmarks: post-SFT (pre-RL) and post-RL, same protocol
S_MATH500 = [.354, .760, .742, .750, .732, .732]
S_MINERVA = [.228, .324, .312, .335, .309, .305]
S_AIME24 = [.021, .154, .167, .163, .192, .179]
S_AIME25 = [.029, .171, .183, .212, .188, .208]
S_AMC23 = [.212, .537, .547, .559, .562, .522]
B_MATH500 = [.470, .752, .754, .756, .738, .720]
B_MINERVA = [.232, .346, .335, .349, .309, .309]
B_AIME24 = [.042, .146, .192, .158, .175, .154]
B_AIME25 = [.037, .183, .188, .196, .204, .188]
B_AMC23 = [.212, .503, .559, .537, .556, .522]
BENCH_W = [500, 272, 30, 30, 40]                    # problems per benchmark

RL = [.0938, .4258, .4336, .4023, .4082, .4062]     # post-GRPO eval_reward
CLIP = [.996, .459, .496, .533, .533, .535]         # still capped after RL
TLEN = ["256", "3846", "3691", "3864", "3764", "4704"]

# ---- derived rows (same formulas as the page) --------------------------------
def wavg(sets):
    tot = sum(BENCH_W)
    return [sum(s[i] * w for s, w in zip(sets, BENCH_W)) / tot for i in range(6)]

B_WAVG = wavg([B_MATH500, B_MINERVA, B_AIME24, B_AIME25, B_AMC23])
S_WAVG = wavg([S_MATH500, S_MINERVA, S_AIME24, S_AIME25, S_AMC23])
B_MEAN = [f"{(B_MATH500[i] + B_MINERVA[i] + B_AIME24[i] + B_AIME25[i] + B_AMC23[i]) / 5:.3f}"
          for i in range(6)]
RL_MINUS_SFT = [f"{b - s:+.3f}" for b, s in zip(B_WAVG, S_WAVG)]

fmt = lambda v: v if isinstance(v, str) else f"{v:.3f}"

def rho(vals):
    s = spearman(vals, B_WAVG)
    return "—" if s is None else f"{s:+.2f}"

ROWS: list[tuple[str, str, list]] = []   # (section, metric, 6 values)
add = lambda sec, name, vals: ROWS.append((sec, name, vals))

sec = "SFT checkpoint"
add(sec, "tokens seen (M)", TOK)
add(sec, "actual % of SFT tokens", PCT)
add(sec, "optimizer step", STEP)
add(sec, "SFT val loss (math)", VLOSS)
sec = "Pre-RL probe — pass@k (100 samples × 100 DAPO prompts)"
for j, k in enumerate(K):
    add(sec, f"pass@{k}", [PASSK[i][j] for i in range(6)])
sec = "Pre-RL probe — signal@k (P[group of k is non-degenerate], hypergeometric)"
for j, k in enumerate(K[1:], start=1):
    add(sec, f"signal@{k}", [SIGK[i][j] for i in range(6)])
sec = "Pre-RL probe — reward_std@k (mean within-group reward SD)"
for j, k in enumerate(K[1:], start=1):
    add(sec, f"reward_std@{k}", [RSTDK[i][j] for i in range(6)])
sec = "Pre-RL probe, single-draw variant — pass@k on the first k samples only"
for j, k in enumerate(K):
    add(sec, f"pass@{k} (first-k)", [F_PASSK[i][j] for i in range(6)])
sec = "Pre-RL probe, single-draw variant — signal@k on the first k samples only"
for j, k in enumerate(K[1:], start=1):
    add(sec, f"signal@{k} (first-k)", [F_SIGK[i][j] for i in range(6)])
sec = "Pre-RL probe, single-draw variant — reward_std@k on the first k samples only"
for j, k in enumerate(K[1:], start=1):
    add(sec, f"reward_std@{k} (first-k)", [F_RSTDK[i][j] for i in range(6)])
sec = "Pre-RL probe — format & confidence"
add(sec, "terminated frac", TERM)
add(sec, "mean generation length", GLEN)
add(sec, "score | stopped", SCORE_STOPPED)
add(sec, "score | capped", SCORE_CAPPED)
add(sec, "median stopped length", MED_STOPPED_LEN)
add(sec, "first-gen NLL (per prompt)", NLL)
add(sec, "first-gen NLL (token-weighted)", NLLW)
add(sec, "mean token prob (1/ppl)", INVPPL)
sec = "Post-SFT — held-out benchmarks (pass@1: greedy MATH-500/Minerva, avg@8 AIME/AMC)"
add(sec, "MATH-500 (SFT only)", S_MATH500)
add(sec, "Minerva (SFT only)", S_MINERVA)
add(sec, "AIME-24 (SFT only)", S_AIME24)
add(sec, "AIME-25 (SFT only)", S_AIME25)
add(sec, "AMC-23 (SFT only)", S_AMC23)
add(sec, "5-benchmark weighted mean (SFT only)", S_WAVG)
sec = "Post-RL — GRPO (250 steps × 64 completions/step, seed 1)"
add(sec, "eval_reward (64 prompts × 8 gens)", RL)
add(sec, "still capped after RL", CLIP)
add(sec, "mean terminated length", TLEN)
sec = "Post-RL — held-out benchmarks"
add(sec, "MATH-500 (greedy, n=500)", B_MATH500)
add(sec, "Minerva (greedy, n=272)", B_MINERVA)
add(sec, "AIME-24 (avg@8, n=30)", B_AIME24)
add(sec, "AIME-25 (avg@8, n=30)", B_AIME25)
add(sec, "AMC-23 (avg@8, n=40)", B_AMC23)
add(sec, "5-benchmark mean", B_MEAN)
add(sec, "5-benchmark weighted mean (w = problem counts; the ρ target)", B_WAVG)
add(sec, "RL − SFT, weighted mean (what GRPO added)", RL_MINUS_SFT)


def main():
    out = STUDY_E_MATRIX
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "metric", *DOSES, "rho_vs_bench"])
        for section, name, vals in ROWS:
            w.writerow([section, name, *[fmt(v) for v in vals], rho(vals)])
    print(f"wrote {out} ({len(ROWS)} metric rows)")


if __name__ == "__main__":
    main()
