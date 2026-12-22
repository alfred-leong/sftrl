"""Pick n (number of traces) for a pure-SFT arm.

n = the largest prefix of the fixed trace order with
    trace_cost(n) + gpu_cost(startup + E_max epochs of SFT on n traces) <= budget,
where GPU time per training token comes from the throughput calibration run
(sft.yaml throughput_file, e.g. reports/qwen3-1.7b/sft_throughput.json). Training tokens = prompt + target + <|im_end|> tokens.

    python -m src.sft_plan [--budget 500] [--num-gpus 8]   # prints the plan for every scenario
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from src.data import ROOT, load_split, load_yaml, sft_lengths, xdir


def scenarios(cost: dict, active_only: bool = True) -> dict:
    active = cost.get("active_trace_scenarios") if active_only else None
    return {f"{name}@{kf}": (c_gen, kf) for name, c_gen in cost["trace_price_scenarios"].items()
            for kf in cost["kept_fraction_scenarios"] if active is None or name in active}


def throughput(num_gpus: int) -> dict:
    t = json.loads((ROOT / load_yaml("sft.yaml")["throughput_file"]).read_text())
    # scale aggregate throughput linearly with GPU count if planning for a different count
    tps = t["tokens_per_s"] * num_gpus / t["num_gpus"]
    return {"tokens_per_s": tps, "startup_s": t["startup_s"], "calibrated_on_gpus": t["num_gpus"]}


def plan(scenario: str, budget: float | None = None, num_gpus: int | None = None, pool=None) -> dict:
    cost = load_yaml("cost.yaml")["cost"]
    sft = load_yaml("sft.yaml")
    budget = cost["budget_usd"] if budget is None else budget
    G = cost["num_gpus"] if num_gpus is None else num_gpus
    c_gen, kf = scenarios(cost, active_only=False)[scenario]
    pool = load_split("pool") if pool is None else pool
    thr = throughput(G)
    usd_per_gpu_s = cost["c_gpu_usd_per_gpu_hour"] * G / 3600
    trace = c_gen / 1e6 * pool.target_tokens.cumsum().to_numpy() / kf
    # GPU time from the student's own token counts (= pool.sft_tokens for Qwen3; Llama tokenizes differently);
    # trace cost above always uses the teacher (Qwen3-tokenizer) target_tokens
    sft_len = sft_lengths("pool")
    assert len(sft_len) == len(pool)
    gpu = usd_per_gpu_s * (thr["startup_s"] + sft["e_max"] * sft_len.cumsum() / thr["tokens_per_s"])
    total = trace + gpu
    n = int(np.searchsorted(total, budget, side="right"))          # total is increasing
    full_pool = n == len(pool)
    i = n - 1
    return {"scenario": scenario, "c_gen": c_gen, "kept_fraction": kf, "effective_price": c_gen / kf,
            "budget_usd": budget, "num_gpus": G, "e_max": sft["e_max"], "n": n, "full_pool": full_pool,
            "planned_trace_usd": float(trace[i]) if n else 0.0, "planned_gpu_usd": float(gpu[i]) if n else 0.0,
            "planned_total_usd": float(total[i]) if n else 0.0,
            "planned_unspent_usd": budget - (float(total[i]) if n else 0.0),
            "trace_tokens": int(pool.target_tokens.iloc[:n].sum()), "train_tokens_per_epoch": int(sft_len[:n].sum()),
            "throughput": thr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--num-gpus", type=int, default=None)
    a = ap.parse_args()
    pool = load_split("pool")
    out = {}
    for s in scenarios(load_yaml("cost.yaml")["cost"]):
        p = plan(s, a.budget, a.num_gpus, pool)
        out[s] = p
        print(f"{s:28s} n={p['n']:6d} trace ${p['planned_trace_usd']:7.2f} gpu ${p['planned_gpu_usd']:7.2f} "
              f"unspent ${p['planned_unspent_usd']:7.2f}{'  (full pool)' if p['full_pool'] else ''}")
    if a.budget is None:
        xdir("reports").mkdir(parents=True, exist_ok=True)
        (xdir("reports") / "sft_plan.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
