"""Checkpoint lists for the SFT->RL transition analysis (temp-1.0 val evals and readiness features).

    EXP=<qwen3-1.7b-sft2rl|llama-3.2-3b-sft2rl> python -m src.transition_ckpts {temp1|readiness}

Prints comma-separated tag=path for the given EXP (mixed study + its pure study from mix.yaml base_exp).
  temp1:     pure RL final, pure SFT best, each mixed run's SFT best (= GRPO start) and its GRPO checkpoints
             (Llama: every GRPO checkpoint; Qwen: the final one)
  readiness: base model and every saved SFT checkpoint of the mixed runs (half-epoch, best, final); for
             sft25_rl75 the half-epoch checkpoints come from the rerun sft25_rl75_rerun (the original saved none)
"""
from __future__ import annotations

import json
import sys

import yaml

from src.data import EXP, ROOT, data_cfg, xdir

MIX = yaml.safe_load((ROOT / "configs/exp" / EXP / "mix.yaml").read_text())
PURE = ROOT / "runs" / MIX["base_exp"]


def idx(run):
    p = run / "eval_index.json"
    return json.loads(p.read_text()) if p.exists() else []


def temp1():
    out = {}
    rl = idx(PURE / "rl/main")
    out[rl[-1]["tag"]] = rl[-1]["path"]
    sft = idx(PURE / "sft" / MIX["scenario"])
    b = next(p for p in sft if p["kind"] == "best")
    out[b["tag"]] = b["path"]
    for v in MIX["variants"]:
        b = next(p for p in idx(xdir("runs") / "sft" / v) if p["kind"] == "best")
        out[b["tag"]] = b["path"]
        pts = idx(xdir("runs") / "rl" / v)
        for p in (pts if EXP.startswith("llama") else pts[-1:]):
            out[p["tag"]] = p["path"]
    return out


def readiness():
    out = {"base": str(ROOT / data_cfg()["model_path"])}
    for v in MIX["variants"]:
        pts = idx(xdir("runs") / "sft" / v)
        if not any(p["kind"] == "epoch" for p in pts):
            pts += [p for p in idx(xdir("runs") / "sft" / f"{v}_rerun") if p["kind"] == "epoch"
                    and p["step"] < next(q["step"] for q in pts if q["kind"] == "best")]
        for p in sorted(pts, key=lambda p: p.get("step", 0)):
            if p["kind"] in ("epoch", "best", "final"):
                out.setdefault(p["tag"], p["path"])
    return out


if __name__ == "__main__":
    print(",".join(f"{k}={v}" for k, v in {"temp1": temp1, "readiness": readiness}[sys.argv[1]]().items()))
