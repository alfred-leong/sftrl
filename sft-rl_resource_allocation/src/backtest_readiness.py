"""Backtest of RL-readiness features (src/readiness.py) as predictors of the realised GRPO gain.

    <python with matplotlib> src/backtest_readiness.py

GRPO starts per model (Qwen3-1.7B-Base, Llama-3.2-3B): pure RL (from the base model, whole pool) and the three
mixed runs (from the SFT min-val-loss checkpoint, on the rest of the pool). For each start: the readiness features
of the start checkpoint (256 unseen pool problems x 8 rollouts at the GRPO sampling) and the realised outcome:
  gain    = val mean@8 at $500 - val mean@8 of the start checkpoint
  gain/$  = gain per $100 of GRPO spend
  final   = val mean@8 at $500
at the evaluation sampling (temp 0.6, top_p 0.95) and, for the mixed starts, at the GRPO rollout sampling
(temp 1.0, top_p 1.0; eval_results/<EXP>/temp1.0; the base model was not re-evaluated at temp 1.0).
Leave-one-model-out: a 1-feature linear fit on one model's starts predicts the other model's.
Also plots the features along each SFT run (half-epoch checkpoints, GRPO start marked).
Writes reports/transition_analysis/{backtest.md, readiness_vs_sft.png, readiness_vs_gain.png}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot import BASE_GRAY, INK, INK2, SERIES, md_table, style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "transition_analysis"
MODELS = [("Qwen3-1.7B-Base", "qwen3-1.7b-sft2rl", "qwen3-1.7b"), ("Llama-3.2-3B", "llama-3.2-3b-sft2rl", "llama-3.2-3b")]
VARIANTS = [("sft25_rl75", 0.25), ("sft50_rl50", 0.50), ("sft75_rl25", 0.75)]
FEATS = [("mean_acc", "mean reward"), ("pass_at_k", "pass@8"), ("frac_mixed", "share of groups with signal"),
         ("finished_frac", "share finished"), ("finished_acc", "accuracy of finished"), ("mean_len", "mean length"),
         ("entropy", "entropy (nats/token)")]
BUDGET = 500.0


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def val(root, tag):
    s = jl(root / tag / "summary.json")
    try:
        return s["sets"]["val"]["mean@8"]
    except (TypeError, KeyError):
        return None


def starts():
    rows = []
    for model, E, B in MODELS:
        ev, t1, rd = ROOT / "eval_results" / E, ROOT / "eval_results" / E / "temp1.0", ROOT / "eval_results" / E / "readiness"
        pts = jl(ROOT / "runs" / B / "rl/main/eval_index.json")
        rows.append({"model": model, "E": E, "start": "pure RL (base)", "frac": 0.0, "feat": jl(rd / "base/features.json"),
                     "prior": 0.0, "v0": val(ROOT / "eval_results" / B, "base"), "v1": None,
                     "f0": val(ROOT / "eval_results" / B, pts[-1]["tag"]), "f1": val(t1, pts[-1]["tag"]),
                     "curve0": [(p["cum_usd"], val(ROOT / "eval_results" / B, p["tag"])) for p in pts]})
        for v, frac in VARIANTS:
            sft = jl(ROOT / "runs" / E / "sft" / v / "summary.json")
            sidx = jl(ROOT / "runs" / E / "sft" / v / "eval_index.json")
            best = next(p for p in sidx if p["kind"] == "best")
            rl = jl(ROOT / "runs" / E / "rl" / v / "summary.json")
            pts = jl(ROOT / "runs" / E / "rl" / v / "eval_index.json")
            rows.append({"model": model, "E": E, "start": f"{v} (SFT best)", "frac": frac,
                         "feat": jl(rd / best["tag"] / "features.json"), "prior": rl["prior_usd"],
                         "v0": val(ev, best["tag"]), "v1": val(t1, best["tag"]),
                         "f0": val(ev, pts[-1]["tag"]), "f1": val(t1, pts[-1]["tag"]),
                         "curve0": [(best["cum_usd"], val(ev, best["tag"]))] + [(p["cum_usd"], val(ev, p["tag"])) for p in pts],
                         "curve1": [(best["cum_usd"], val(t1, best["tag"]))] + [(p["cum_usd"], val(t1, p["tag"])) for p in pts]})
    for r in rows:
        r["grpo_usd"] = BUDGET - r["prior"]
        for t in "01":
            v0, f = r[f"v{t}"], r[f"f{t}"]
            r[f"gain{t}"] = (f - v0) if (f is not None and v0 is not None) else None
            r[f"rate{t}"] = (100 * r[f"gain{t}"] / r["grpo_usd"]) if r[f"gain{t}"] is not None else None
    return rows


def sft_paths():
    """features along each SFT run: [(epoch, cum_usd, is_best, feat)] per (model, variant)."""
    out = {}
    for model, E, B in MODELS:
        rd = ROOT / "eval_results" / E / "readiness"
        base = jl(rd / "base/features.json")
        for v, _ in VARIANTS:
            sidx = jl(ROOT / "runs" / E / "sft" / v / "eval_index.json")
            best = next(p for p in sidx if p["kind"] == "best")
            pts = [(0.0, base, False)]
            for p in sorted((p for p in sidx if p["kind"] == "epoch"), key=lambda p: p["step"]):
                f = jl(rd / p["tag"] / "features.json")
                if f is None:      # runs without epoch checkpoints: features of the rerun (same seed/config)
                    f = jl(rd / p["tag"].replace(f"sft_{v}_", f"sft_{v}_rerun_") / "features.json")
                pts.append((p["epoch"], f, p["step"] == best["step"]))
            if len(pts) == 1:      # original run saved no epoch checkpoints: use the rerun's + the original best/final
                rer = jl(ROOT / "runs" / E / "sft" / f"{v}_rerun" / "eval_index.json") or []
                for p in sorted((p for p in rer if p["kind"] == "epoch" and p["step"] < best["step"]), key=lambda p: p["step"]):
                    pts.append((p["epoch"], jl(rd / p["tag"] / "features.json"), False))
                pts.append((best.get("epoch", 2.0), jl(rd / best["tag"] / "features.json"), True))
                fin = next((p for p in sidx if p["kind"] == "final"), None)
                if fin and fin["step"] > best["step"]:
                    sm = jl(ROOT / "runs" / E / "sft" / v / "summary.json")
                    pts.append((sm["epochs_trained"], jl(rd / fin["tag"] / "features.json"), False))
            out[(model, v)] = [p for p in pts if p[1] is not None]
    return out


def lomo(rows, feat, target):
    """1-feature OLS on one model's starts -> predictions for the other model's. Returns per held-out model
    (MAE, Spearman of prediction vs truth, does argmax(pred) pick the argmax(truth) start)."""
    res = {}
    for model, _, _ in MODELS:
        tr = [r for r in rows if r["model"] != model and r[target] is not None and r["feat"][feat] is not None]
        te = [r for r in rows if r["model"] == model and r[target] is not None and r["feat"][feat] is not None]
        if len(tr) < 2 or len(te) < 2:
            continue
        x, y = np.array([r["feat"][feat] for r in tr]), np.array([r[target] for r in tr])
        b, a = np.polyfit(x, y, 1)
        xt, yt = np.array([r["feat"][feat] for r in te]), np.array([r[target] for r in te])
        pred = a + b * xt
        res[model] = (float(np.abs(pred - yt).mean()), float(spearmanr(pred, yt)[0]) if b != 0 else float("nan"),
                      bool(np.argmax(pred) == np.argmax(yt)), len(te))
    return res


def fmt(x, d=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def report(rows):
    md = ["# RL-readiness backtest", "",
          "_Generated by `src/backtest_readiness.py`. Features: `src/readiness.py` on 256 pool problems unseen by every "
          "mixed-run SFT checkpoint, 8 rollouts each at the GRPO sampling (temp 1.0, top_p 1.0, 8,192 tokens). "
          "Outcomes: val mean@8 (100 problems x 8; noise about ±0.015). t0.6 = evaluation sampling, t1.0 = GRPO "
          "rollout sampling (mixed starts only: the base model was not re-evaluated at temp 1.0)._", "",
          "## GRPO starts: features and realised outcome", ""]
    head = ["Model", "GRPO start", "GRPO $"] + [h for _, h in FEATS] + ["val start t0.6", "val $500 t0.6", "gain t0.6",
                                                                       "val start t1.0", "val $500 t1.0", "gain t1.0"]
    body = []
    for r in rows:
        f = r["feat"]
        body.append([r["model"], r["start"], f"{r['grpo_usd']:.0f}"] +
                    [fmt(f[k], 0) if k == "mean_len" else fmt(f[k]) for k, _ in FEATS] +
                    [fmt(r["v0"]), fmt(r["f0"]), fmt(r["gain0"]), fmt(r["v1"]), fmt(r["f1"]), fmt(r["gain1"])])
    md += md_table(head, body, n_left=2) + [""]

    targets = [("gain0", "GRPO gain, t0.6"), ("rate0", "gain per $100 GRPO, t0.6"), ("f0", "val at $500, t0.6"),
               ("gain1", "GRPO gain, t1.0 (mixed)"), ("f1", "val at $500, t1.0")]
    md += ["## Within-model rank correlation (Spearman) of start feature with outcome", "",
           "Per model over its GRPO starts (4 at t0.6 incl. pure RL, 3 at t1.0). With n = 3-4, only |rho| = 1 "
           "is notable and even that is weak evidence (p = 0.08 for n = 4 under the null).", ""]
    body = []
    for k, h in FEATS:
        row = [h]
        for t, _ in targets:
            for model, _, _ in MODELS:
                rs = [r for r in rows if r["model"] == model and r[t] is not None]
                row.append(fmt(spearmanr([r["feat"][k] for r in rs], [r[t] for r in rs])[0], 2) if len(rs) >= 3 else "–")
        body.append(row)
    md += md_table(["Feature"] + [f"{h} ({m.split('-')[0]})" for _, h in targets for m, _, _ in MODELS], body, n_left=1) + [""]

    md += ["## Leave-one-model-out", "",
           "1-feature linear fit on the other model's starts, applied to the held-out model's. MAE = mean absolute error "
           "of the predicted outcome; rho = Spearman of predicted vs. realised; pick = the start predicted best is the "
           "realised best.", ""]
    body = []
    for k, h in FEATS:
        row = [h]
        for t, _ in targets[:3] + targets[3:4]:
            res = lomo(rows, k, t)
            for model, _, _ in MODELS:
                m = res.get(model)
                row.append(f"{m[0]:.3f} / {fmt(m[1], 2)} / {'yes' if m[2] else 'no'}" if m else "–")
        body.append(row)
    md += md_table(["Feature"] + [f"{h}: held out {m.split('-')[0]}" for _, h in targets[:4] for m, _, _ in MODELS],
                   body, n_left=1) + [""]
    return md


def plots(rows, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    show = [("mean_acc", "mean reward"), ("frac_mixed", "share of groups with signal"), ("finished_frac", "share finished"),
            ("entropy", "entropy (nats/token)")]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), dpi=150)
    for r, (model, _, _) in enumerate(MODELS):
        for ax, (k, h) in zip(axes[r], show):
            for i, (v, _) in enumerate(VARIANTS):
                pts = paths[(model, v)]
                ax.plot([p[0] for p in pts], [p[1][k] for p in pts], color=SERIES[i + 1], linewidth=2, marker="o",
                        markersize=5, markeredgecolor="white")
                for e, f, b in pts:
                    if b:
                        ax.plot([e], [f[k]], marker="D", markersize=9, color=SERIES[i + 1], markeredgecolor="white",
                                linestyle="none", zorder=5)
            style(ax, "SFT epochs", h)
            ax.set_title(f"{model}: {h}", color=INK, fontsize=10, loc="left")
    hs = [Line2D([], [], color=SERIES[i + 1], linewidth=2, marker="o", markersize=5, markeredgecolor="white")
          for i in range(len(VARIANTS))] + [Line2D([], [], color=INK2, marker="D", markersize=8, linestyle="none")]
    fig.legend(hs, [f"{v} SFT (share {f:.2f})" for v, f in VARIANTS] + ["min-val-loss checkpoint = GRPO start"],
               loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle("RL-readiness along SFT (256 unseen pool problems x 8 rollouts, temp 1.0)", color=INK, fontsize=13,
                 x=0.01, ha="left")
    fig.text(0.01, 0.935, "Epoch 0 = base model. Qwen 25/75: epoch checkpoints from the rerun (same seed/config).",
             color=INK2, fontsize=9, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(REP / "readiness_vs_sft.png")
    plt.close(fig)

    feats = [("mean_acc", "mean reward"), ("frac_mixed", "share of groups with signal"), ("finished_frac", "share finished"),
             ("entropy", "entropy (nats/token)")]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), dpi=150)
    for r, (t, yl) in enumerate([("gain0", "GRPO gain in val mean@8, temp 0.6"), ("gain1", "GRPO gain in val mean@8, temp 1.0")]):
        for ax, (k, h) in zip(axes[r], feats):
            for j, (model, _, _) in enumerate(MODELS):
                rs = [x for x in rows if x["model"] == model and x[t] is not None]
                mk = "o" if j == 0 else "s"
                ax.scatter([x["feat"][k] for x in rs], [x[t] for x in rs], s=60, marker=mk,
                           c=[BASE_GRAY if x["frac"] == 0 else SERIES[[f for _, f in VARIANTS].index(x["frac"]) + 1] for x in rs],
                           edgecolors="white", zorder=3)
                ax.plot(*zip(*sorted((x["feat"][k], x[t]) for x in rs)), color=INK2, linewidth=0.8,
                        linestyle="-" if j == 0 else "--", zorder=2)
            ax.axhline(0, color=BASE_GRAY, linewidth=0.8, linestyle=":")
            style(ax, f"{h} at GRPO start", yl)
            ax.set_title(f"{yl.split(',')[1].strip()}: gain vs. {h}", color=INK, fontsize=10, loc="left")
    hs = [Line2D([], [], color=INK2, marker="o", linestyle="-", markersize=7), Line2D([], [], color=INK2, marker="s", linestyle="--", markersize=7),
          Line2D([], [], color=BASE_GRAY, marker="o", linestyle="none", markersize=7)] + \
         [Line2D([], [], color=SERIES[i + 1], marker="o", linestyle="none", markersize=7) for i in range(len(VARIANTS))]
    fig.legend(hs, [MODELS[0][0], MODELS[1][0], "pure RL (from base)"] + [v for v, _ in VARIANTS], loc="lower center",
               ncol=6, frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle("Realised GRPO gain (val mean@8 at $500 minus at GRPO start) vs. readiness features at the start",
                 color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(REP / "readiness_vs_gain.png")
    plt.close(fig)


def main():
    REP.mkdir(parents=True, exist_ok=True)
    rows = starts()
    paths = sft_paths()
    md = report(rows)
    md += ["## Readiness along each SFT run", ""]
    for (model, v), pts in paths.items():
        body = [[f"{e:g}" + (" (best)" if b else ""), fmt(f["mean_acc"]), fmt(f["pass_at_k"]), fmt(f["frac_mixed"]),
                 fmt(f["finished_frac"]), fmt(f["mean_len"], 0), fmt(f["entropy"])] for e, f, b in pts]
        md += [f"### {model} {v}", ""] + md_table(["SFT epoch", "mean reward", "pass@8", "groups with signal", "finished",
                                                   "mean length", "entropy"], body, n_left=1) + [""]
    md += ["## Plots", "", "- `readiness_vs_sft.png`: features against SFT epochs per run (diamond = GRPO start)",
           "- `readiness_vs_gain.png`: realised GRPO gain against each start feature, both models", ""]
    (REP / "backtest.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    plots(rows, paths)


if __name__ == "__main__":
    main()
