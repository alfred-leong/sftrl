"""Can a checkpoint signal pick when to stop SFT and switch to GRPO?

Ground truth: the Llama-3.2-3B 75/25 switch runs. One SFT run (open_r1_class traces, $375 SFT budget); GRPO to $500
from its epoch-1.5, epoch-2 (min val loss, the default) and epoch-2.5 checkpoints, with the same pool, ledger and seed.
For each signal, the switch point it picks among those three is compared with the best realised outcome after GRPO.

    <python with matplotlib> -m src.plot_switch_signals
    -> reports/transition_analysis/{switch_point_signals.png, switch_point_scorecard.png, switch_point.md}
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "eval_results/llama-3.2-3b-sft2rl"
REP = ROOT / "reports/transition_analysis"
INK, INK2, GRID = "#1f1f1f", "#5a5a5a", "#e5e5e5"
CAND = [1.5, 2.0, 2.5]                                   # switch points that were actually run through GRPO
CAND_C = {1.5: "#2a78d6", 2.0: "#8c8c8c", 2.5: "#eb6834"}
EPOCHS = [0.5, 1.0, 1.5, 2.0, 2.5]
SFT_TAG = {0.5: "sft_sft75_rl25_epoch_0.5", 1.0: "sft_sft75_rl25_epoch_1", 1.5: "sft_sft75_rl25_epoch_1.5",
           2.0: "sft_sft75_rl25_best", 2.5: "sft_sft75_rl25_final"}
RL_TAG = {1.5: "rl_sft75_rl25_from_ep1.5_step_77", 2.0: "rl_sft75_rl25_step_64", 2.5: "rl_sft75_rl25_from_ep2.5_step_62"}
VAL_NOISE = 0.015                                        # val mean@8 noise (100 problems x 8), see backtest.md


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def score(tag, s, m, sub=""):
    d = jl(E / sub / tag / "summary.json")
    try:
        return d["sets"][s][m]
    except (TypeError, KeyError):
        return None


def feat(ep, k):
    d = jl(E / "readiness" / SFT_TAG[ep] / "features.json")
    return d[k] if d else None


def val_loss():
    h = jl(ROOT / "runs/llama-3.2-3b-sft2rl/sft/sft75_rl25/summary.json")["val_history"]
    return {round(x["epoch"] * 2) / 2: x["val_loss"] for x in h}


OUTCOMES = [  # name, {epoch: value after GRPO to $500}, noise half-width or None
    ("Val mean@8, t0.6", {e: score(RL_TAG[e], "val", "mean@8") for e in CAND}, VAL_NOISE),
    ("MATH-500, t0.6", {e: score(RL_TAG[e], "math500", "mean@4") for e in CAND}, None),
    ("Val mean@8, t1.0", {e: score(RL_TAG[e], "val", "mean@8", "temp1.0") for e in CAND}, VAL_NOISE),
]


def signals():
    vl = val_loss()
    return [  # name, group, {epoch: value}, +1 = higher means "switch here", -1 = lower
        ("SFT val loss (default rule)", "SFT training", vl, -1),
        ("Just train longest (SFT epochs)", "SFT training", {e: e for e in EPOCHS}, +1),
        ("SFT ckpt val mean@8, t0.6", "SFT checkpoint eval", {e: score(SFT_TAG[e], "val", "mean@8") for e in EPOCHS}, +1),
        ("SFT ckpt MATH-500, t0.6", "SFT checkpoint eval", {e: score(SFT_TAG[e], "math500", "mean@4") for e in EPOCHS}, +1),
        ("SFT ckpt val mean@8, t1.0", "SFT checkpoint eval",
         {e: score(SFT_TAG[e], "val", "mean@8", "temp1.0") for e in EPOCHS}, +1),
        ("Readiness: mean reward", "RL-readiness (rollouts, t1.0)", {e: feat(e, "mean_acc") for e in EPOCHS}, +1),
        ("Readiness: groups with signal", "RL-readiness (rollouts, t1.0)", {e: feat(e, "frac_mixed") for e in EPOCHS}, +1),
        ("Readiness: share finished", "RL-readiness (rollouts, t1.0)", {e: feat(e, "finished_frac") for e in EPOCHS}, +1),
        ("Readiness: entropy (nats/tok)", "RL-readiness (rollouts, t1.0)", {e: feat(e, "entropy") for e in EPOCHS}, +1),
        ("Readiness: mean length (tok)", "RL-readiness (rollouts, t1.0)", {e: feat(e, "mean_len") for e in EPOCHS}, -1),
    ]


def pick(vals, sign):
    c = {e: vals[e] for e in CAND if vals.get(e) is not None}
    return max(c, key=lambda e: sign * c[e]) if c else None


def style(ax, xlabel="", ylabel=""):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def fig_signals(sigs):
    fig = plt.figure(figsize=(19, 12.5), dpi=150)
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 0.02, 1, 1], hspace=0.6, wspace=0.32)
    # row 0: ground truth
    for i, (name, v, noise) in enumerate(OUTCOMES):
        ax = fig.add_subplot(gs[0, i])
        best = max(v, key=v.get)
        for e in CAND:
            ax.bar(e, v[e], width=0.35, color=CAND_C[e], alpha=1 if e == best else 0.55)
            if noise:
                ax.errorbar(e, v[e], yerr=noise, color=INK, capsize=4, linewidth=1)
            ax.text(e, v[e] + (noise or 0) + max(v.values()) * 0.03, f"{v[e]:.3f}" + (" ★" if e == best else ""),
                    ha="center", fontsize=10, fontweight="bold" if e == best else "normal", color=INK)
        ax.set_ylim(0, max(v.values()) * 1.3)
        ax.set_xticks(CAND, ["ep 1.5", "ep 2\n(min val loss)", "ep 2.5"])
        style(ax, "GRPO starts from SFT checkpoint", "score after GRPO to \$500")
        ax.set_title(f"Outcome after GRPO:\n{name} · best = ep {best:g}", fontsize=11, color=INK, loc="left")
    ax = fig.add_subplot(gs[0, 3:])
    ax.axis("off")
    ax.text(0, 0.95, "How to read this", fontsize=12, fontweight="bold", color=INK, va="top")
    ax.text(0, 0.78,
            "Top: the realised result of switching SFT → GRPO at each of the three\n"
            "checkpoints actually tried (Llama-3.2-3B, 75/25 split, one seed).\n"
            "Error bars: val noise ≈ ±0.015 (100 problems × 8).\n\n"
            "Bottom: each candidate signal along the SFT run. Coloured points =\n"
            "the three switch points; ★ = the one the signal would pick\n"
            "(its best value among them). Title: ✓/✗ = whether that pick is the\n"
            "realised best on [val t0.6 | MATH-500 | val t1.0].\n\n"
            "The realised best itself flips with the eval temperature:\n"
            "ep 2.5 at temp 0.6, ep 1.5 at temp 1.0.",
            fontsize=10, color=INK2, va="top", linespacing=1.45)
    # rows 2-3: signals
    bests = [max(v, key=v.get) for _, v, _ in OUTCOMES]
    for i, (name, group, vals, sign) in enumerate(sigs):
        ax = fig.add_subplot(gs[2 + i // 5, i % 5])
        xs = [e for e in EPOCHS if vals.get(e) is not None]
        ax.plot(xs, [vals[e] for e in xs], color="#b5b5b5", linewidth=1.5, marker="o", markersize=4, zorder=1)
        p = pick(vals, sign)
        for e in CAND:
            if vals.get(e) is None:
                continue
            ax.scatter(e, vals[e], s=260 if e == p else 70, marker="*" if e == p else "o", color=CAND_C[e],
                       edgecolor="white", linewidth=0.8, zorder=3)
        ax.axvspan(1.3, 2.7, color="#f4f4f4", zorder=0)
        ax.set_xticks(EPOCHS, [f"{e:g}" for e in EPOCHS])
        ax.set_xlim(0.3, 2.7)
        style(ax, "SFT epochs", "")
        marks = " ".join("✓" if p == b else "✗" for b in bests)
        arrow = "↑" if sign > 0 else "↓"
        ax.set_title(f"{name}\n{arrow} = switch · picks ep {p:g}   [{marks}]", fontsize=10, color=INK, loc="left")
    fig.suptitle("Which signal picks the right moment to stop SFT and switch to GRPO?  "
                 "(Llama-3.2-3B, 75/25: SFT \$375 → GRPO to \$500)", fontsize=14, color=INK, x=0.06, ha="left", y=0.965)
    out = REP / "switch_point_signals.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_scorecard(sigs):
    """Regret of each signal's pick (best realised outcome minus the picked switch point's), per outcome."""
    rows, picks = [], []
    for name, _, vals, sign in sigs:
        p = pick(vals, sign)
        picks.append(p)
        rows.append([max(v.values()) - v[p] for _, v, _ in OUTCOMES])
    R = np.array(rows)
    fig, ax = plt.subplots(figsize=(10.5, 0.55 * len(sigs) + 2.2), dpi=150)
    vmax = R.max() or 1
    ax.imshow(R, cmap="Reds", vmin=0, vmax=vmax * 1.4, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            r = R[i, j]
            noise = OUTCOMES[j][2]
            txt = "✓ best" if r == 0 else f"−{r:.3f}" + (" (noise)" if noise and r <= noise else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                    color="white" if r > vmax * 0.8 else INK, fontweight="bold" if r == 0 else "normal")
    ax.set_xticks(range(len(OUTCOMES)), [o[0] for o in OUTCOMES], fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(sigs)), [f"{s[0]}  →  ep {p:g}" for s, p in zip(sigs, picks)], fontsize=10)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    groups = [s[1] for s in sigs]
    for i in range(1, len(groups)):
        if groups[i] != groups[i - 1]:
            ax.axhline(i - 0.5, color="white", linewidth=4)
    ax.set_title("Regret of each signal's pick: best realised score − score of the switch point it picks\n"
                 "(Llama-3.2-3B 75/25, candidates ep 1.5 / 2 / 2.5; '(noise)' = within ±0.015 val noise)",
                 fontsize=11, color=INK, loc="left", pad=40)
    out = REP / "switch_point_scorecard.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out, picks, R


def write_md(sigs, picks, R):
    f = lambda x: "–" if x is None else (f"{x:.3f}" if abs(x) < 10 else f"{x:.0f}")
    md = ["# When to stop SFT and switch to GRPO: signal backtest", "",
          "_Generated by `src/plot_switch_signals.py`. Ground truth = Llama-3.2-3B 75/25 switch runs: one SFT run "
          "($375, open_r1_class traces), then GRPO to $500 from its epoch-1.5, epoch-2 (min val loss) and epoch-2.5 "
          "checkpoints; same pool, ledger, seed. One seed; val noise about ±0.015._", "",
          "## Realised outcome after GRPO to $500", "",
          "| Switch at | " + " | ".join(o[0] for o in OUTCOMES) + " |", "|:--|" + "--:|" * len(OUTCOMES)]
    for e in CAND:
        md.append(f"| ep {e:g} | " + " | ".join(f(o[1][e]) for o in OUTCOMES) + " |")
    md += ["", "## Signals at the candidate switch points, and what each picks", "",
           "| Signal | dir | ep 1.5 | ep 2 | ep 2.5 | picks | regret: " + " | regret: ".join(o[0] for o in OUTCOMES) + " |",
           "|:--|:--|--:|--:|--:|--:|" + "--:|" * len(OUTCOMES)]
    for (name, _, vals, sign), p, r in zip(sigs, picks, R):
        md.append(f"| {name} | {'↑' if sign > 0 else '↓'} | " + " | ".join(f(vals.get(e)) for e in CAND)
                  + f" | ep {p:g} | " + " | ".join("0 ✓" if x == 0 else f"{x:.3f}" for x in r) + " |")
    md += ["", "Plots: `switch_point_signals.png` (outcomes and each signal along SFT), "
           "`switch_point_scorecard.png` (regret matrix).", ""]
    (REP / "switch_point.md").write_text("\n".join(md))


def main():
    sigs = signals()
    print(fig_signals(sigs))
    out, picks, R = fig_scorecard(sigs)
    print(out)
    write_md(sigs, picks, R)
    print(REP / "switch_point.md")


if __name__ == "__main__":
    main()
