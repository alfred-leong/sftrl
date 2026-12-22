"""Single source of truth for WHERE this study's data lives and WHICH arm is active.

Every path the math-gsm pipeline touches resolves through here, so moving the study to
another machine means setting environment variables rather than editing files.

    GSM_ARM          06b | 17b          which SFT arm (default 06b)
    SFT2RL_DATA      /path/to/data      parent dir; each arm lives in <parent>/math-gsm-<arm>
    SFT2RL_DATA_06B  /path/to/06b/tree  per-arm override, wins over SFT2RL_DATA
    SFT2RL_DATA_17B  /path/to/17b/tree

With none of them set, the defaults are this cluster's original locations, so existing
runs keep working untouched.

WHY AN ARM SWITCH AT ALL. The two arms share dose names (ck11..ck228) and JSON schema, so
reading the 0.6B tree while analysing the 1.7B raises nothing -- it just yields wrong
numbers. Four such mix-ups were found and fixed during the 1.7B build (see
logs/math_gsm_17b_findings.md, "Code hazards"). Routing every path through one switch is
what stops a fifth.
"""
from __future__ import annotations

import os
from pathlib import Path

ARM = os.environ.get("GSM_ARM", "06b")
if ARM not in ("06b", "17b"):
    raise SystemExit(f"GSM_ARM must be 06b or 17b, got {ARM!r}")

_DEFAULT = {
    "06b": "/home/daohieu/maplecg_nfs_public/alfred/sft2rl-transition-signal/math-gsm",
    "17b": "/home/daohieu/maplecg_nfs_public/daohieu/sft2rl-transition-signal/math-gsm-17b",
}

# HF repo subtree per arm -- merge_all.sh stages adapters from here.
HF_REPO = "sft2rl/math-gsm"
HF_ARM = {"06b": "gsm8k-qwen3-06b", "17b": "gsm8k-qwen3-17b"}[ARM]
BASE_MODEL = {"06b": "Qwen/Qwen3-0.6B-Base", "17b": "Qwen/Qwen3-1.7B-Base"}[ARM]


def data_root(arm: str = ARM) -> Path:
    """Where this arm's merged models, generations and curves live."""
    per = os.environ.get(f"SFT2RL_DATA_{arm.upper()}")
    if per:
        return Path(per)
    base = os.environ.get("SFT2RL_DATA")
    if base:
        return Path(base) / f"math-gsm-{arm}"
    return Path(_DEFAULT[arm])


REPO = Path(__file__).resolve().parents[2]
G = data_root()
META = REPO / "data" / ("math_gsm_meta" if ARM == "06b" else "math_gsm17b_meta")
OUT = REPO / ("results_updated" if ARM == "06b" else "results_updated_17b")
SEEDS = ("seed1", "seed2", "seed3")

# Per-seed generation dirs. seed1 keeps the original flat layout so nothing already on
# disk has to move; seed2/seed3 live in their own subtree.
def gen_dir(seed: str, corpus: str) -> Path:
    """corpus: 'gen' (RL-data probe) | 'gen_sft' (SFT-data) | 'gen_eval' (eval benchmarks)"""
    return G / corpus if seed == "seed1" else G / seed / corpus


if __name__ == "__main__":
    print(f"ARM        {ARM}")
    print(f"G          {G}")
    print(f"META       {META}")
    print(f"OUT        {OUT}")
    print(f"BASE_MODEL {BASE_MODEL}")
    for s in SEEDS:
        print(f"  {s}: gen={gen_dir(s,'gen')}")
