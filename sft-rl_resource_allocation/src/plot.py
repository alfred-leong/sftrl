"""Results table and plots from run summaries + eval results (stdlib + yaml + matplotlib only).

    <python with matplotlib> src/plot.py      # e.g. /home/alfred/miniconda3/envs/jobs/bin/python

Writes (<EXP> = qwen3-1.7b when EXP is unset):
  reports/<EXP>/results.md                    table: base / pure RL / pure SFT per trace-price scenario
  reports/<EXP>/val_mean8_vs_cost.png         validation mean@8 vs cumulative $ (both arms, one axis)
  reports/README.md                           cross-model index (all experiment namespaces)
  reports/<EXP>/sft_vs_price.png              final val mean@8 vs effective trace price; RL as a line,
                                              break-even price marked if the lines cross
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import os

import yaml

ROOT = Path(__file__).resolve().parents[1]
# same experiment namespace as src.data (EXP env var); plot.py runs outside the verl env, so no import
EXP = os.environ.get("EXP", "").strip()
NS = EXP or "qwen3-1.7b"                              # original 1.7B study (EXP unset): <kind>/qwen3-1.7b
EVAL, RUNS, REP = ROOT / "eval_results" / NS, ROOT / "runs" / NS, ROOT / "reports" / NS
# validated categorical slots (dataviz reference palette), fixed order: RL, then SFT scenarios
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BASE_GRAY = "#52514e"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SETS = [("val", "mean@8"), ("val", "pass@8"), ("math500", "mean@4"), ("aime24", "mean@16"),
        ("aime25", "mean@16"), ("amc23", "mean@16")]


def cfg(name):
    c = yaml.safe_load((ROOT / "configs" / name).read_text())
    o = ROOT / "configs" / "exp" / EXP / name
    if EXP and o.exists():
        for k, v in (yaml.safe_load(o.read_text()) or {}).items():
            c[k] = {**c[k], **v} if isinstance(v, dict) and isinstance(c.get(k), dict) else v
    return c


def ev(tag):
    p = EVAL / tag / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def metric(e, s, m):
    try:
        return e["sets"][s][m]
    except (TypeError, KeyError):
        return None


def runs():
    cost = cfg("cost.yaml")["cost"]
    out = []
    rl = sorted((RUNS / "rl").glob("*/eval_index.json"))
    for i, idx in enumerate(rl):
        out.append({"arm": "RL", "name": f"pure RL ({idx.parent.name})", "dir": idx.parent, "color": SERIES[0]})
    for j, idx in enumerate(sorted((RUNS / "sft").glob("*/eval_index.json"))):
        sc = idx.parent.name                        # e.g. frontier_mid@1.0
        name, kf = sc.split("@")
        c_gen = cost["trace_price_scenarios"][name]
        out.append({"arm": "SFT", "name": f"pure SFT, {name} (${c_gen:g}/M, kept {kf})", "dir": idx.parent,
                    "color": SERIES[1 + j], "scenario": sc, "eff_price": c_gen / float(kf)})
    for r in out:
        r["summary"] = json.loads((r["dir"] / "summary.json").read_text())
        r["points"] = json.loads((r["dir"] / "eval_index.json").read_text())
        sel = "best" if r["arm"] == "SFT" else "final"
        r["selected"] = next((p for p in r["points"] if p["kind"] == sel), r["points"][-1])
    return out


def fmt(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


# headline metric columns: (set, metric, header)
COLS = [("val", "mean@8", "Val mean@8"), ("val", "pass@8", "Val pass@8"), ("math500", "mean@4", "MATH-500"),
        ("aime24", "mean@16", "AIME24"), ("aime25", "mean@16", "AIME25"), ("amc23", "mean@16", "AMC23")]


def md_table(head, rows, bold_cols=(), n_left=2):
    """Markdown table; in each column index of bold_cols the largest numeric value is bolded."""
    rows = [list(r) for r in rows]
    for c in bold_cols:
        vals = [float(r[c]) for r in rows if r[c] not in ("–", "")]
        if vals:
            for r in rows:
                if r[c] not in ("–", "") and float(r[c]) == max(vals):
                    r[c] = f"**{r[c]}**"
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(":--" if i < n_left else "--:" for i in range(len(head))) + "|"]
    return out + ["| " + " | ".join(r) + " |" for r in rows]


def score_cells(tag):
    e = ev(tag)
    return [fmt(metric(e, s, m)) for s, m, _ in COLS] + [pct(metric(e, "val", "truncated_frac"))]


def ckpt_rows(r):
    """(checkpoint label, eval tag, cum $ at ckpt) for the rows of one run: SFT best + final, RL final."""
    pts = {p["kind"]: p for p in r["points"]}
    s = r["summary"]
    if r["arm"] == "RL":
        f = pts.get("final", r["points"][-1])
        return [(f"final (step {f.get('step')})", f["tag"], f["cum_usd"])]
    b, f = pts.get("best"), pts.get("final")
    out = []
    if b:
        out.append((f"best val loss (ep {b.get('epoch', s.get('best_epoch')):g}, step {b.get('step')})", b["tag"], b["cum_usd"]))
    if f:
        same = b and f["tag"] == b["tag"]
        ep = s.get("epochs_trained")
        lab = f"final (ep {ep:.2f}, step {f.get('step')})" + (" = best" if same else "")
        if not same:
            out.append((lab, f["tag"], f["cum_usd"]))
        else:
            out[-1] = (out[-1][0] + "; also final", b["tag"], b["cum_usd"])
    return out


def table(rs):
    dcfg = cfg("data.yaml")
    model = dcfg["model_id"].split("/")[-1]
    llama = dcfg.get("prepare_module") == "src.prepare_llama"
    budget = cfg("cost.yaml")["cost"].get("budget_usd", 500)
    ecfg = cfg("eval.yaml")
    md = [f"# {model}: pure SFT vs pure RL at ${budget:g}", "",
          f"_Generated by `src/plot.py`{f' (EXP={EXP})' if EXP else ''}. Spend = purchased traces + training GPU time; "
          "evaluation is not charged._", "",
          f"Evaluation: temperature {ecfg['sampling']['temperature']}, top-p {ecfg['sampling']['top_p']}, "
          f"max {ecfg['sampling']['max_tokens']} response tokens, seed {ecfg['sampling']['seed']}. "
          "Val = 100 held-out Openr1-Math prompts (mean@8, pass@8); MATH-500 mean@4; AIME24/25 and AMC23 mean@16. "
          "'Cut off' = share of val responses that hit the token cap. Bold = best in column.", ""]

    # ---- 1. scores
    prep = "plain-text template, weights unchanged" if llama else "`<think>` tokens re-initialised"
    rows = [["Base", f"start point for both arms ({prep})", "0"] + score_cells("base")]
    if ev("base_original"):
        rows.append(["Base, original weights", "reference only", "–"] + score_cells("base_original"))
    for r in rs:
        nm = "Pure RL (GRPO)" if r["arm"] == "RL" else f"SFT {r['scenario'].split('@')[0]} (${r['eff_price']:g}/M)"
        for lab, tag, usd in ckpt_rows(r):
            rows.append([nm, lab, f"{usd:.0f}"] + score_cells(tag))
    md += ["## Scores", ""]
    md += md_table(["Model", "Checkpoint", "Spend at ckpt ($)"] + [h for _, _, h in COLS] + ["Val cut off"], rows,
                   bold_cols=range(3, 3 + len(COLS)))
    md += ["", "SFT is selected two ways: the checkpoint with the lowest validation loss (the pre-registered choice), "
           "and the last checkpoint of the run. RL has no validation-loss selection; its final checkpoint is used.", ""]
    rl_pending = not any(r["arm"] == "RL" for r in rs)
    if rl_pending:
        md += ["_Pure RL: not finished yet; rows are added when its evaluations exist._", ""]

    # ---- 2. spend
    rows = []
    for r in rs:
        s = r["summary"]
        rows.append(["Pure RL (GRPO)" if r["arm"] == "RL" else f"SFT {r['scenario'].split('@')[0]}",
                     f"{r['eff_price']:g}" if r["arm"] == "SFT" else "–",
                     f"{s.get('n_traces'):,}" if r["arm"] == "SFT" else "–",
                     f"{s['cum_trace_usd']:.2f}", f"{s['cum_gpu_usd']:.2f}", f"{s['cum_total_usd']:.2f}",
                     f"{s['unspent_usd']:.2f}", f"{s['train_gpu_hours']:.1f}", str(s.get("steps", "–")),
                     f"{s['epochs_trained']:.2f}" if r["arm"] == "SFT" else "–", f"`{s.get('stop_reason')}`"])
    md += ["## Spend per run", ""]
    md += md_table(["Run", "Trace price ($/M)", "Traces", "Trace $", "GPU $", "Total $", "Unspent $", "Train GPU-h",
                    "Steps", "Epochs", "Stop reason"], rows, n_left=1)
    md += ["", "SFT stops after E_max = 3 epochs or when validation loss rises (`val_upturn`); RL stops when the budget "
           "is spent. GPU $ includes checkpoint and in-training validation pauses."]
    thr = json.loads((ROOT / cfg("sft.yaml")["throughput_file"]).read_text()) if (ROOT / cfg("sft.yaml")["throughput_file"]).exists() else {}
    eval_h = sum(json.loads(p.read_text()).get("eval_gpu_hours", 0.0) for p in EVAL.glob("*/summary.json"))
    md += [f"Not charged to either arm: SFT throughput calibration ${thr.get('cost_usd_not_charged_to_arms', 0):.2f}; "
           f"evaluation {eval_h:.1f} GPU-h.", ""]

    # ---- 3. RL trajectory
    for r in rs:
        if r["arm"] != "RL":
            continue
        rows = [["0 (base)", "0"] + score_cells("base")]
        for p in r["points"]:
            if ev(p["tag"]):
                rows.append([str(p.get("step")), f"{p['cum_usd']:.0f}"] + score_cells(p["tag"]))
        md += ["## Pure RL by checkpoint (one per $50 spent)", ""]
        md += md_table(["Step", "Spend ($)"] + [h for _, _, h in COLS] + ["Val cut off"], rows, bold_cols=range(2, 2 + len(COLS)), n_left=0)
        md += [""]

    # ---- 4. SFT milestones (checkpoints saved when spend crossed a $100 mark during training)
    rows = []
    for r in rs:
        if r["arm"] != "SFT":
            continue
        for p in r["points"]:
            if p["kind"] == "milestone" and p["tag"] != "base" and ev(p["tag"]):
                rows.append([f"SFT {r['scenario'].split('@')[0]}", p["label"], f"{p['cum_usd']:.0f}"] + score_cells(p["tag"]))
    if rows:
        md += ["## SFT checkpoints at spend milestones", "",
               "Trace purchase is paid up front, so lower milestones fall before the first training step (= base model) "
               "and are omitted.", ""]
        md += md_table(["Run", "Checkpoint", "Spend ($)"] + [h for _, _, h in COLS] + ["Val cut off"], rows)
        md += [""]

    md += ["## Plots", "", "- `val_mean8_vs_cost.png`: validation mean@8 against cumulative spend, both arms",
           "- `sft_vs_price.png`: SFT validation mean@8 against trace price, with pure RL as a reference line", ""]
    (REP / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def style(ax, xlabel, ylabel):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)


def plots(rs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base_v = metric(ev("base"), "val", "mean@8")
    # ---- 1. val mean@8 vs cumulative $
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for r in rs:
        pts = sorted(((p["cum_usd"], metric(ev(p["tag"]), "val", "mean@8")) for p in r["points"]
                      if p["kind"] in ("milestone", "final")), key=lambda t: t[0])
        pts = [(x, y) for x, y in pts if y is not None]
        xs, ys = [0.0] + [x for x, _ in pts], [base_v] + [y for _, y in pts]
        ax.plot(xs, ys, color=r["color"], linewidth=2, marker="o", markersize=5, label=r["name"],
                markeredgecolor="white", markeredgewidth=1.5)
        sel = metric(ev(r["selected"]["tag"]), "val", "mean@8")
        if sel is not None and r["arm"] == "SFT":
            ax.plot([r["selected"]["cum_usd"]], [sel], marker="*", markersize=12, color=r["color"],
                    markeredgecolor="white", markeredgewidth=1)
    if base_v is not None:
        ax.plot([0], [base_v], marker="o", markersize=6, color=BASE_GRAY, label="base model")
    style(ax, "cumulative spend ($, traces + training GPU)", "validation mean@8")
    ax.set_title("Validation accuracy vs. spend (★ = SFT min-val-loss checkpoint)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(REP / "val_mean8_vs_cost.png")
    plt.close(fig)

    # ---- 2. final val mean@8 vs effective trace price
    sft = sorted([(r["eff_price"], metric(ev(r["selected"]["tag"]), "val", "mean@8"), r) for r in rs if r["arm"] == "SFT"],
                 key=lambda t: t[0])
    sft = [t for t in sft if t[1] is not None]
    fin = sorted([(r["eff_price"], metric(ev(next((p["tag"] for p in r["points"] if p["kind"] == "final"), r["selected"]["tag"])), "val", "mean@8"))
                  for r in rs if r["arm"] == "SFT"])
    fin = [t for t in fin if t[1] is not None]
    rl = [metric(ev(r["selected"]["tag"]), "val", "mean@8") for r in rs if r["arm"] == "RL"]
    rl_v = rl[0] if rl else None
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    if sft:
        ax.plot([p for p, _, _ in sft], [v for _, v, _ in sft], color=SERIES[1], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label="pure SFT (min-val-loss ckpt)")
        for p, v, r in sft:
            ax.annotate(f"{r['scenario'].split('@')[0]}\nn={r['summary'].get('n_traces')}", (p, v), textcoords="offset points",
                        xytext=(6, 6), fontsize=8, color=INK2)
    if fin:
        ax.plot([p for p, _ in fin], [v for _, v in fin], color=SERIES[1], linewidth=1.5, linestyle="--", marker="s",
                markersize=6, markeredgecolor="white", markeredgewidth=1.5, label="pure SFT (final ckpt)")
    if rl_v is not None:
        ax.axhline(rl_v, color=SERIES[0], linewidth=2, label="pure RL (final)")
    if base_v is not None:
        ax.axhline(base_v, color=BASE_GRAY, linewidth=1, linestyle=":", label="base model")
    cross = None
    if rl_v is not None and len(sft) >= 2:
        for (p0, v0, _), (p1, v1, _) in zip(sft, sft[1:]):
            d0, d1 = v0 - rl_v, v1 - rl_v
            if d0 == 0 or d0 * d1 < 0:
                t = d0 / (d0 - d1) if d0 != d1 else 0
                cross = math.exp(math.log(p0) + t * (math.log(p1) - math.log(p0)))   # interpolate in log price
                break
    if cross:
        ax.axvline(cross, color=INK2, linewidth=1, linestyle="--")
        ax.annotate(f"break-even ≈ ${cross:.1f}/M", (cross, rl_v), textcoords="offset points", xytext=(6, -14),
                    fontsize=9, color=INK)
    ax.set_xscale("log")
    if sft:
        ax.set_xticks([p for p, _, _ in sft], [f"${p:g}" for p, _, _ in sft])
        ax.minorticks_off()
    style(ax, "effective trace price  c_gen / kept_fraction  ($ per 1M output tokens, log)", "validation mean@8")
    ax.set_title("Pure SFT vs pure RL at $500", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(REP / "sft_vs_price.png")
    plt.close(fig)
    if rl_v is not None and sft:
        print("break-even price:", f"${cross:.2f}/M" if cross else "lines do not cross in the measured range")


def index():
    """reports/README.md: one cross-model summary over every experiment namespace with results."""
    global EXP, EVAL, RUNS, REP
    keep = (EXP, EVAL, RUNS, REP)
    exps = [""] + sorted(d.name for d in (ROOT / "configs" / "exp").iterdir() if d.is_dir())
    rows, links = [], []
    mixes = [e for e in exps if e and (ROOT / "configs/exp" / e / "mix.yaml").exists()]
    exps = [e for e in exps if e not in mixes]               # mixed-allocation studies have their own report
    for e in exps:
        EXP = e
        EVAL, RUNS, REP = [ROOT / k / (e or "qwen3-1.7b") for k in ("eval_results", "runs", "reports")]
        if not ev("base"):
            continue
        model = cfg("data.yaml")["model_id"].split("/")[-1]
        rs = runs()
        rel = f"{e or 'qwen3-1.7b'}/results.md"
        links.append(f"- [{model}]({rel})" + ("" if any(r["arm"] == "RL" for r in rs) else " — pure RL still running"))
        v = lambda tag: fmt(metric(ev(tag), "val", "mean@8")) if tag else "–"
        rl = next((r for r in rs if r["arm"] == "RL"), None)
        row = [model, v("base"), v(ckpt_rows(rl)[0][1]) if rl else "running"]
        for sc in ("open_r1_class", "frontier_mid", "frontier_flagship"):
            r = next((r for r in rs if r["arm"] == "SFT" and r["scenario"].startswith(sc + "@")), None)
            if not r:
                row.append("–")
                continue
            pts = {p["kind"]: p["tag"] for p in r["points"]}
            row.append(f"{v(pts.get('best'))} / {v(pts.get('final'))}")
        rows.append(row)
    EXP, EVAL, RUNS, REP = keep
    md = ["# Results index", "", "Pure SFT vs pure RL at a fixed $500 budget (traces + training GPU time), "
          "one study per base model. Validation mean@8 on 100 held-out Openr1-Math prompts; full tables "
          "(MATH-500, AIME24/25, AMC23, spend) in each model's report.", ""] + links + [""]
    md += md_table(["Base model", "Base", "Pure RL (final)", "SFT open_r1 $2/M (best val loss / final)",
                    "SFT mid $12/M (best / final)", "SFT flagship $30/M (best / final)"], rows, n_left=1)
    if mixes:
        md += ["", "Mixed SFT -> GRPO allocations (src/plot_mix.py):", ""] + [f"- [{e}]({e}/results.md)" for e in mixes]
    (ROOT / "reports" / "README.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    REP.mkdir(parents=True, exist_ok=True)
    rs = runs()
    table(rs)
    plots(rs)
    index()
