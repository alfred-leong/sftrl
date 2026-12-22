"""Cross-study tables for reports/overall_report.md (all numbers read from eval_results/**/summary.json
and runs/**/eval_index.json; nothing is typed in by hand).

    python src/overall_report.py            # prints the tables block as markdown
    python src/overall_report.py --write    # replaces the block between the TABLES markers in reports/overall_report.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "eval_results"
MODELS = [  # (display name, pure study EXP, mixed study EXP or None)
    ("Qwen3-1.7B-Base", "qwen3-1.7b", "qwen3-1.7b-sft2rl"),
    ("Llama-3.2-3B", "llama-3.2-3b", "llama-3.2-3b-sft2rl"),
    ("Qwen3-4B-Base", "qwen3-4b", None),
]
MIX = [("sft25_rl75", "25 / 75"), ("sft50_rl50", "50 / 50"), ("sft75_rl25", "75 / 25")]
SWITCH = [("sft75_rl25_from_ep1.5", "75 / 25, GRPO from SFT epoch 1.5"), ("sft75_rl25_from_ep2.5", "75 / 25, GRPO from SFT epoch 2.5")]
SCEN = [("open_r1_class", "$2/M"), ("frontier_mid", "$12/M"), ("frontier_flagship", "$30/M")]
SETS = [("val", 8), ("math500", 4), ("aime24", 16), ("aime25", 16), ("amc23", 16)]


def cum_usd() -> dict:
    out = {}
    for f in ROOT.glob("runs/*/*/*/eval_index.json"):
        if "_superseded" in str(f):
            continue
        exp = f.parts[-4]
        for e in json.load(open(f)):
            out[(exp, e["tag"])] = e["cum_usd"]
    return out


def summ(exp: str, tag: str, sub: str = "") -> dict | None:
    p = EV / exp / sub / tag / "summary.json" if sub else EV / exp / tag / "summary.json"
    return json.load(open(p))["sets"] if p.exists() else None


def last_rl(exp: str, run: str = "main") -> str:
    idx = json.load(open(ROOT / "runs" / exp / "rl" / run / "eval_index.json"))
    return max(idx, key=lambda e: e["step"])["tag"]


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def rows() -> list[dict]:
    """One row per (model, allocation) at the end of its budget."""
    usd, out = cum_usd(), []
    for name, pure, mixed in MODELS:
        def add(arm, share, exp, tag, note=""):
            out.append({"model": name, "arm": arm, "share": share, "exp": exp, "tag": tag, "note": note,
                        "usd": 0.0 if tag == "base" else usd.get((exp, tag)), "s": summ(exp, tag)})
        add("Base model", "–", pure, "base")
        add("Pure RL (GRPO)", "0", pure, last_rl(pure))
        if mixed:
            for v, lab in MIX:
                add(f"SFT -> GRPO {lab}", f"{int(lab[:2]) / 100:.2f}", mixed, last_rl(mixed, v))
            for v, lab in SWITCH:
                if (ROOT / "runs" / mixed / "rl" / v / "eval_index.json").exists():
                    add(f"SFT -> GRPO {lab}", "0.75", mixed, last_rl(mixed, v), "switch run")
        for sc, price in SCEN:
            for sel in ("best", "final"):
                tag = f"sft_{sc}@1.0_{sel}"
                if summ(pure, tag):
                    add(f"Pure SFT, traces at {price} ({'min val loss' if sel == 'best' else 'last'} ckpt)", "1", pure, tag)
    return out


def table_main(rs) -> str:
    h = ("| Model | Allocation (SFT / GRPO % of $500) | Spent $ | Val mean@8 | Val pass@8 | MATH-500 mean@4 | AIME24 mean@16 "
         "| AIME25 mean@16 | AMC23 mean@16 | Val cut off |\n|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|")
    lines = [h]
    best = {}
    for r in rs:  # bold = best per model per column (excluding base)
        if r["tag"] == "base" or not r["s"]:
            continue
        for s, k in SETS:
            best[(r["model"], s)] = max(best.get((r["model"], s), -1), r["s"][s][f"mean@{k}"])
        best[(r["model"], "pass")] = max(best.get((r["model"], "pass"), -1), r["s"]["val"]["pass@8"])
    for r in rs:
        s = r["s"]
        cell = lambda key, v: (f"**{v:.3f}**" if r["tag"] != "base" and abs(v - best[(r["model"], key)]) < 1e-9 else f"{v:.3f}")
        vals = [cell("val", s["val"]["mean@8"]), cell("pass", s["val"]["pass@8"])] + [cell(n, s[n][f"mean@{k}"]) for n, k in SETS[1:]]
        lines.append(f"| {r['model']} | {r['arm']} | {r['usd']:.0f} | "
                     + " | ".join(vals) + f" | {s['val']['truncated_frac'] * 100:.0f}% |")
    return "\n".join(lines)


def table_passk(rs) -> str:
    lines = ["| Model | Allocation | Val pass@8 | MATH-500 pass@4 | AIME24 pass@16 | AIME25 pass@16 | AMC23 pass@16 |",
             "|:--|:--|--:|--:|--:|--:|--:|"]
    for r in rs:
        if "final" in r["tag"] or ("Pure SFT" in r["arm"] and "$2/M" not in r["arm"]):
            continue
        s = r["s"]
        lines.append(f"| {r['model']} | {r['arm']} | " + " | ".join(f3(s[n][f"pass@{k}"]) for n, k in SETS) + " |")
    return "\n".join(lines)


def table_temp(rs) -> str:
    lines = ["| Model | Allocation | Val mean@8 t0.6 -> t1.0 | Val pass@8 t0.6 -> t1.0 | Val cut off t0.6 -> t1.0 | MATH-500 t0.6 -> t1.0 | AMC23 t0.6 -> t1.0 |",
             "|:--|:--|:--|:--|:--|:--|:--|"]
    for name, pure, mixed in MODELS:
        if not mixed:
            continue
        for r in [x for x in rs if x["model"] == name and x["tag"] != "base"]:
            t1 = summ(mixed, r["tag"], "temp1.0")
            if not t1:
                continue
            tb = summ(mixed, r["tag"], "temp1.0_bench") or {}
            s = r["s"]
            pair = lambda a, b: f"{f3(a)} -> {f3(b)}"
            lines.append(f"| {name} | {r['arm']} | {pair(s['val']['mean@8'], t1['val']['mean@8'])} | "
                         f"{pair(s['val']['pass@8'], t1['val']['pass@8'])} | "
                         f"{s['val']['truncated_frac'] * 100:.0f}% -> {t1['val']['truncated_frac'] * 100:.0f}% | "
                         f"{pair(s['math500']['mean@4'], tb.get('math500', {}).get('mean@4'))} | "
                         f"{pair(s['amc23']['mean@16'], tb.get('amc23', {}).get('mean@16'))} |")
    return "\n".join(lines)


def block() -> str:
    rs = rows()
    return ("<!-- TABLES:BEGIN (generated by src/overall_report.py; do not edit by hand) -->\n\n"
            "### Table 1. Final checkpoint of every allocation at $500 (temp 0.6, top_p 0.95)\n\n" + table_main(rs) +
            "\n\nBold = best per model and column (base model excluded). 'Spent $' = traces + training GPU when the checkpoint was saved"
            " (pure SFT runs stop early and leave money unspent). Val cut off = share of val responses that hit the 8,192-token cap."
            " Qwen3-1.7B pure SFT at $2/M ran all 3 epochs without a val-loss rise, so its min-val-loss checkpoint is also its last."
            "\n\n### Table 2. pass@k of the same checkpoints\n\n" + table_passk(rs) +
            "\n\n### Table 3. Evaluation at the GRPO rollout sampling (temp 1.0, top_p 1.0) vs. the standard evaluation (temp 0.6, top_p 0.95)\n\n"
            + table_temp(rs) + "\n\n'–' = not evaluated at temp 1.0 (benchmarks at temp 1.0 were run for Llama only).\n\n"
            "<!-- TABLES:END -->")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    b = block()
    if not a.write:
        print(b)
        return
    p = ROOT / "reports" / "overall_report.md"
    t = p.read_text()
    i, j = t.index("<!-- TABLES:BEGIN"), t.index("<!-- TABLES:END -->") + len("<!-- TABLES:END -->")
    p.write_text(t[:i] + b + t[j:])
    print(f"updated {p}")


if __name__ == "__main__":
    main()
