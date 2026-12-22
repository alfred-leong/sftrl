"""Evaluate every checkpoint of every finished run (not charged to the budget).

    python -m src.eval_runs [--runs runs/qwen3-1.7b/sft/frontier_mid@1.0,runs/qwen3-1.7b/rl/main] [--gpus 0,...,7] [extra evaluate args]

Per run it evaluates: each cost-milestone checkpoint, the best (SFT: min val loss) and the final
checkpoint, and (SFT) each intermediate epoch checkpoint if the run saved them. Milestones whose model is still the base model (SFT: crossed by the trace purchase
alone) reuse the base evaluation. Writes <run>/eval_index.json:
    [{"label", "tag", "path", "cum_usd", "kind"}...]
Evaluations already present in eval_results/<EXP>/<tag>/summary.json are skipped.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.data import ROOT, data_cfg, xdir

BASE_TAG = "base"


def sft_points(run: Path) -> list[dict]:
    s = json.loads((run / "summary.json").read_text())
    name = run.name
    pts = []
    for m, v in s["milestones"].items():
        if v is None:
            continue
        if v["step"] == 0:
            pts.append({"label": f"milestone_{m}", "tag": BASE_TAG, "path": v["path"], "cum_usd": v["cum_total_usd"], "kind": "milestone"})
        else:
            pts.append({"label": f"milestone_{m}", "tag": f"sft_{name}_milestone_{m}", "path": v["path"],
                        "cum_usd": v["cum_total_usd"], "kind": "milestone"})
    best = next((h for h in s["val_history"] if h["step"] == s["best_step"]), None)
    if s.get("best_path") and best:
        pts.append({"label": "best", "tag": f"sft_{name}_best", "path": s["best_path"], "cum_usd": best["cum_total_usd"],
                    "kind": "best", "step": s["best_step"], "epoch": s["best_epoch"]})
    if not (best and s["best_step"] == s["steps"]):          # final differs from best
        pts.append({"label": "final", "tag": f"sft_{name}_final", "path": s["final_path"], "cum_usd": s["cum_total_usd"],
                    "kind": "final", "step": s["steps"]})
    else:
        pts.append({**pts[-1], "label": "final", "kind": "final"})
    # intermediate epoch checkpoints (sft.yaml save_every_epochs); an epoch saved at the best or final
    # step is the same model, so it reuses that evaluation
    same = {p["step"]: p["tag"] for p in pts if p.get("step")}
    for e, v in sorted(s.get("epoch_checkpoints", {}).items(), key=lambda kv: kv[1]["step"]):
        pts.append({"label": f"epoch_{e}", "tag": same.get(v["step"], f"sft_{name}_epoch_{e}"), "path": v["path"],
                    "cum_usd": v["cum_total_usd"], "kind": "epoch", "step": v["step"], "epoch": float(e)})
    return pts


def rl_points(run: Path) -> list[dict]:
    s = json.loads((run / "summary.json").read_text())
    ckdir = Path(s["checkpoint_dir"])
    pts = []
    steps = sorted(int(k) for k in s["checkpoints"])
    for st in steps:
        pts.append({"label": f"step_{st}", "tag": f"rl_{run.name}_step_{st}",
                    "path": str(ckdir / f"global_step_{st}" / "actor" / "huggingface"),
                    "cum_usd": s["checkpoints"][str(st)], "kind": "final" if st == steps[-1] else "milestone", "step": st})
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None, help="comma list of run dirs (default: all under runs/<EXP>/sft and runs/<EXP>/rl; EXP unset: qwen3-1.7b)")
    ap.add_argument("--gpus", default=None)
    a, extra = ap.parse_known_args()
    runs = [ROOT / r for r in a.runs.split(",")] if a.runs else \
        sorted((xdir("runs") / "sft").glob("*")) + sorted((xdir("runs") / "rl").glob("*"))
    todo = [{"label": "base", "tag": BASE_TAG, "path": str(ROOT / data_cfg()["model_path"])}]
    for run in runs:
        if not (run / "summary.json").exists():
            print(f"skip {run} (no summary.json: not finished)")
            continue
        pts = sft_points(run) if "/sft/" in str(run) else rl_points(run)
        (run / "eval_index.json").write_text(json.dumps(pts, indent=1))
        todo += pts
    seen = set()
    for p in todo:
        if p["tag"] in seen or (xdir("eval_results") / p["tag"] / "summary.json").exists():
            seen.add(p["tag"])
            continue
        seen.add(p["tag"])
        cmd = [sys.executable, "-m", "src.evaluate", "--model", p["path"], "--tag", p["tag"],
               "--ledger-log", str(xdir("runs") / "eval_gpu.jsonl"), "--out-root", str(xdir("eval_results"))] + (["--gpus", a.gpus] if a.gpus else []) + extra
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
