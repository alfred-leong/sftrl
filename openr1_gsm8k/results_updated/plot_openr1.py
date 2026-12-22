"""Study E summary plots: pre/post-RL metrics vs SFT dose, matplotlib PNGs.

Palette: the dataviz reference categorical slots (validated, fixed order) for the
five benchmarks; a sequential blue ramp for the ordered k-series; the weighted
benchmark mean is the red dotted reference on every panel (per request).
Every legend entry carries its Spearman rank correlation with that reference.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
import numpy as np

import os
OUT = os.path.dirname(os.path.abspath(__file__))  # PNGs land next to this script

PCT = [0, 18.3, 41.1, 59.2, 81.8, 100]
LBL = ["p00\n0%", "p20\n18%", "p40\n41%", "p60\n59%", "p80\n82%", "p100\n100%"]

BENCH = {  # name -> (n, values)
    "MATH-500": (500, [.470, .752, .754, .756, .738, .720]),
    "Minerva":  (272, [.232, .346, .335, .349, .309, .309]),
    "AIME-24":  (30,  [.042, .146, .192, .158, .175, .154]),
    "AIME-25":  (30,  [.037, .183, .188, .196, .204, .188]),
    "AMC-23":   (40,  [.212, .503, .559, .537, .556, .522]),
}
WSUM = sum(n for n, _ in BENCH.values())
WAVG = [sum(v[i] * n for n, v in BENCH.values()) / WSUM for i in range(6)]

# same five benchmarks on the post-SFT checkpoints (pre-RL), same protocol, 2026-08-11
BENCH_SFT = {
    "MATH-500": [.354, .760, .742, .750, .732, .732],
    "Minerva":  [.228, .324, .312, .335, .309, .305],
    "AIME-24":  [.021, .154, .167, .163, .192, .179],
    "AIME-25":  [.029, .171, .183, .212, .188, .208],
    "AMC-23":   [.212, .537, .547, .559, .562, .522],
}
WAVG_SFT = [sum(BENCH_SFT[k][i] * n for k, (n, _) in BENCH.items()) / WSUM
            for i in range(6)]

VLOSS = [None, .4247, .4093, .4037, .4034, .4015]
EVAL_REWARD = [.0938, .4258, .4336, .4023, .4082, .4062]
INVPPL = [.154, .573, .594, .597, .562, .592]   # exp(-first_gen_nll) = mean token prob

KS = [1, 2, 4, 8, 16, 32, 64, 100]
# single-draw (first-k) variants, rows = dose p00..p100, cols = KS
FK_PASS = np.array([
    [.09, .16, .26, .38, .46, .60, .74, .76],
    [.39, .46, .52, .61, .71, .79, .84, .88],
    [.39, .47, .59, .69, .76, .78, .83, .84],
    [.48, .56, .60, .66, .72, .77, .82, .86],
    [.40, .50, .57, .69, .73, .76, .82, .86],
    [.36, .42, .55, .62, .74, .82, .83, .87]])
FK_SIG = np.array([
    [0, .15, .26, .38, .46, .60, .74, .76],
    [0, .22, .37, .53, .70, .79, .84, .88],
    [0, .16, .39, .55, .67, .73, .81, .83],
    [0, .19, .38, .53, .63, .72, .79, .84],
    [0, .22, .40, .59, .65, .74, .81, .85],
    [0, .15, .37, .49, .68, .80, .81, .85]])
FK_RSTD = np.array([
    [0, .075, .115, .143, .161, .180, .197, .199],
    [0, .110, .169, .222, .267, .281, .291, .297],
    [0, .080, .177, .230, .257, .266, .275, .279],
    [0, .095, .171, .216, .245, .262, .272, .278],
    [0, .110, .183, .237, .253, .268, .274, .279],
    [0, .075, .166, .205, .254, .283, .281, .283]])

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated slots 1-5
RED = "#d62728"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def spearman(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None]
    if len(pairs) < 3:
        return None
    a2, b2 = zip(*pairs)

    def rank(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r

    ra, rb = rank(a2), rank(b2)
    ra, rb = np.array(ra), np.array(rb)
    da, db = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((da**2).sum() * (db**2).sum())
    return None if den == 0 else float((da * db).sum() / den)


def rho_tag(vals):
    r = spearman(vals, WAVG)
    return "ρ n/a" if r is None else f"ρ={r:+.2f}"


def new_ax(title, ylabel="score", ymax=1.0):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    ax.set_xlabel("% of SFT tokens", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_xticks(PCT, LBL, fontsize=8.5, color=INK2)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    return fig, ax


def wavg_line(ax):
    ax.plot(PCT, WAVG, color=RED, linestyle=":", linewidth=2.4, marker="o",
            markersize=5, label="5-bench weighted mean (reference)", zorder=5)


def legend(ax, ncol=2):
    # legend below the plot, spread over columns
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2, ncol=ncol,
              loc="upper center", bbox_to_anchor=(0.5, -0.18))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# 1 — five benchmarks + weighted mean
fig, ax = new_ax("Held-out benchmarks after GRPO vs SFT dose (seed 1)")
for c, (name, (n, v)) in zip(CAT, BENCH.items()):
    ax.plot(PCT, v, color=c, linewidth=2, marker="o", markersize=5,
            label=f"{name} (n={n}, {rho_tag(v)})")
wavg_line(ax)
legend(ax)
save(fig, "e_plot1_benchmarks.png")

# 2 — SFT val loss + weighted mean
fig, ax = new_ax("SFT validation loss vs post-RL benchmark mean", ymax=0.7)
vl = [v for v in VLOSS if v is not None]
ax.plot(PCT[1:], vl, color=CAT[0], linewidth=2, marker="o", markersize=5,
        label=f"SFT val loss, lower = better ({rho_tag(VLOSS)}, n=5: no p00 run)")
wavg_line(ax)
legend(ax)
save(fig, "e_plot2_valloss.png")

# 3/4/5 — single-draw k-families + weighted mean
for name, M, fname in [("pass@k", FK_PASS, "e_plot3_passk_firstk.png"),
                       ("signal@k", FK_SIG, "e_plot4_signalk_firstk.png"),
                       ("reward_std@k", FK_RSTD, "e_plot5_rstdk_firstk.png")]:
    ymax = 1.0 if name != "reward_std@k" else 0.62
    fig, ax = new_ax(f"{name}, single-draw (first k samples) vs SFT dose", ymax=ymax)
    ramp = colormaps["Blues"]
    for j, k in enumerate(KS):
        col = ramp(0.3 + 0.7 * j / (len(KS) - 1))
        ax.plot(PCT, M[:, j], color=col, linewidth=1.8, marker="o", markersize=4,
                label=f"k={k} ({rho_tag(list(M[:, j]))})")
    wavg_line(ax)
    legend(ax, ncol=3)
    save(fig, fname)

# 6 — GRPO eval_reward + weighted mean
fig, ax = new_ax("In-distribution GRPO eval_reward vs post-RL benchmark mean", ymax=0.7)
ax.plot(PCT, EVAL_REWARD, color=CAT[0], linewidth=2, marker="o", markersize=5,
        label=f"eval_reward, 64 prompts × 8 gens ({rho_tag(EVAL_REWARD)})")
wavg_line(ax)
legend(ax)
save(fig, "e_plot6_evalreward.png")

# 7 — 1/ppl (pre-RL confidence) + weighted mean
fig, ax = new_ax("Mean token probability (1/ppl, pre-RL) vs post-RL benchmark mean", ymax=0.7)
ax.plot(PCT, INVPPL, color=CAT[0], linewidth=2, marker="o", markersize=5,
        label=f"1/ppl of the first generation ({rho_tag(INVPPL)})")
wavg_line(ax)
legend(ax)
save(fig, "e_plot7_invppl.png")

# 8 — post-SFT (dotted) vs post-RL (solid), same color per benchmark
from matplotlib.lines import Line2D
fig, ax = new_ax("Held-out benchmarks: post-SFT (dotted) vs post-RL (solid), seed 1")
for c, (name, (n, v_rl)) in zip(CAT, BENCH.items()):
    ax.plot(PCT, v_rl, color=c, linewidth=2, marker="o", markersize=5)
    ax.plot(PCT, BENCH_SFT[name], color=c, linewidth=2, linestyle=":",
            marker="o", markersize=4)
ax.plot(PCT, WAVG, color=RED, linewidth=2.4, marker="o", markersize=5)
ax.plot(PCT, WAVG_SFT, color=RED, linewidth=2.4, linestyle=":", marker="o", markersize=4)
handles = [Line2D([], [], color=c, linewidth=2, label=n) for c, n in zip(CAT, BENCH)]
handles += [Line2D([], [], color=RED, linewidth=2.4, label="weighted mean"),
            Line2D([], [], color=INK2, linewidth=2, label="post-RL (solid)"),
            Line2D([], [], color=INK2, linewidth=2, linestyle=":", label="post-SFT (dotted)")]
ax.legend(handles=handles, fontsize=8, frameon=False, labelcolor=INK2, ncol=3,
          loc="upper center", bbox_to_anchor=(0.5, -0.18))
save(fig, "e_plot8_sft_vs_rl_benchmarks.png")

print("weighted mean:", [round(w, 4) for w in WAVG])
print("weighted mean (SFT):", [round(w, 4) for w in WAVG_SFT])
