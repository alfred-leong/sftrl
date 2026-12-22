"""RL-readiness features of a checkpoint: how much learning signal GRPO would get from it (analysis only,
not charged to any budget).

    EXP=<exp> python -m src.readiness --ckpts tag=path[,tag=path...] [--n-prompts 256] [--gpus 0,...,7]

Prompts: the LAST n_prompts problems of the pool purchase order. Every mixed run's SFT data is a prefix
pool[:n] with n <= 42,075, so these problems are unseen by every mixed-run SFT checkpoint and inside every
mixed run's GRPO pool. (Pure-SFT runs trained on the whole pool, so their features here are contaminated.)
Sampling = the GRPO rollout setting in configs/rl.yaml (temperature, top_p, max_response_len,
rollouts_per_prompt), same prompt template, stop tokens and grader as training and evaluation.

Per checkpoint writes eval_results/<EXP>/readiness/<tag>/{features.json, samples.jsonl}:
  mean_acc            mean reward (= GRPO training reward at step 1)
  pass_at_k           share of prompts with >= 1 correct sample of k
  frac_mixed          share of prompts with 0 < #correct < k: GRPO groups with nonzero advantage
  frac_all_wrong / frac_all_right
  finished_frac       share of samples that stop before max_response_len
  loop_frac           share of samples truncated in a loop (last 3,000 chars compress below 0.15 with
                      zlib; a normal finished response's tail compresses to ~0.3)
  finished_acc        accuracy among finished samples
  closed_think_frac   share of samples containing '</think>'
  mean_len            mean response tokens
  entropy             mean -log p(sampled token) per token = Monte Carlo estimate of the per-token
                      entropy of the rollout policy (temperature 1, top_p 1: the raw model distribution)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import zlib
from pathlib import Path

import numpy as np

from src.data import as_messages, load_split, load_yaml, prompt_text, tokenizer, xdir
from src.evaluate import _grade, stop_token_ids

LOOP_RATIO = 0.15


def tail_ratio(text: str) -> float:
    t = text[-3000:].encode()
    return len(zlib.compress(t)) / max(1, len(t))


def _worker(gpu: str, model: str, jobs: list, rl: dict, max_model_len: int, mem: float, out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="bfloat16", max_model_len=max_model_len, seed=rl["seed"],
              gpu_memory_utilization=mem, enable_prefix_caching=True)
    stop_ids = stop_token_ids()
    params = [SamplingParams(n=rl["rollouts_per_prompt"], temperature=rl["temperature"], top_p=rl["top_p"],
                             max_tokens=rl["max_response_len"], seed=rl["seed"] + j["key"], stop_token_ids=stop_ids,
                             logprobs=0) for j in jobs]
    outs = llm.generate([{"prompt_token_ids": j["prompt_ids"]} for j in jobs], params)
    with open(out_path, "w") as f:
        for j, o in zip(jobs, outs):
            nll = []
            for c in o.outputs:
                lp = [next(iter(d.values())).logprob for d in (c.logprobs or []) if d]
                nll.append(float(-np.sum(lp)))
            f.write(json.dumps({"id": j["id"], "responses": [c.text for c in o.outputs],
                                "finish": [c.finish_reason for c in o.outputs],
                                "lengths": [len(c.token_ids) for c in o.outputs], "nll_sum": nll}) + "\n")


def features(rows: list[dict]) -> dict:
    corr = np.array([r["correct"] for r in rows], dtype=float)
    k = corr.shape[1]
    fin = np.array([[f != "length" for f in r["finish"]] for r in rows])
    lens = np.array([r["lengths"] for r in rows], dtype=float)
    loop = np.array([[f == "length" and tail_ratio(t) < LOOP_RATIO for f, t in zip(r["finish"], r["responses"])] for r in rows])
    think = np.array([["</think>" in t for t in r["responses"]] for r in rows])
    nc = corr.sum(1)
    return {"n_prompts": len(rows), "k": k, "mean_acc": float(corr.mean()), "pass_at_k": float((nc > 0).mean()),
            "frac_mixed": float(((nc > 0) & (nc < k)).mean()), "frac_all_wrong": float((nc == 0).mean()),
            "frac_all_right": float((nc == k).mean()), "finished_frac": float(fin.mean()), "loop_frac": float(loop.mean()),
            "finished_acc": float(corr[fin].mean()) if fin.any() else None, "closed_think_frac": float(think.mean()),
            "mean_len": float(lens.mean()),
            "entropy": float(sum(sum(r["nll_sum"]) for r in rows) / max(1.0, lens.sum()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True, help="comma list of tag=path")
    ap.add_argument("--n-prompts", type=int, default=256)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    a = ap.parse_args()
    rl, ev = load_yaml("rl.yaml"), load_yaml("eval.yaml")
    gpus = a.gpus.split(",")
    tok = tokenizer()
    pool = load_split("pool").iloc[-a.n_prompts:]
    items = [{"id": int(r.orig_idx), "messages": as_messages(r.prompt), "answer": r.ground_truth} for r in pool.itertuples()]
    jobs = [{"id": it["id"], "key": k, "prompt_ids": tok(prompt_text(tok, it["messages"]), add_special_tokens=False)["input_ids"]}
            for k, it in enumerate(items)]
    ctx = mp.get_context("spawn")
    for spec in a.ckpts.split(","):
        tag, path = spec.split("=", 1)
        out = xdir("eval_results") / "readiness" / tag
        if (out / "features.json").exists():
            print(f"skip {tag} (done)")
            continue
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        procs, paths = [], []
        for g, sh in zip(gpus, [jobs[i::len(gpus)] for i in range(len(gpus))]):
            p_out = str(out / f".shard_{g}.jsonl")
            paths.append(p_out)
            p = ctx.Process(target=_worker, args=(g, str(Path(path).resolve()), sh, rl, ev["max_model_len"],
                                                  ev["gpu_memory_utilization"], p_out))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise SystemExit(f"readiness worker failed for {tag} (exit {p.exitcode})")
        gen = {}
        for p in paths:
            for line in open(p):
                r = json.loads(line)
                gen[r["id"]] = r
            os.remove(p)
        with ctx.Pool(min(32, os.cpu_count() or 8)) as pool_:
            graded = pool_.map(_grade, [(gen[it["id"]]["responses"], it["answer"]) for it in items])
        rows = []
        with open(out / "samples.jsonl", "w") as f:
            for it, gs in zip(items, graded):
                r = {**gen[it["id"]], "answer": it["answer"], "correct": [g["correct"] for g in gs]}
                rows.append(r)
                f.write(json.dumps(r) + "\n")
        feat = {"tag": tag, "model": str(Path(path).resolve()), "wall_s": time.time() - t0,
                "sampling": {k: rl[k] for k in ("temperature", "top_p", "max_response_len", "rollouts_per_prompt", "seed")},
                **features(rows)}
        (out / "features.json").write_text(json.dumps(feat, indent=1))
        print(f"[{tag}] " + ", ".join(f"{k}={v:.3f}" for k, v in feat.items() if isinstance(v, float)), flush=True)


if __name__ == "__main__":
    main()
