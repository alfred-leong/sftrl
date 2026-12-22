"""vLLM evaluation: validation mean@8 / pass@8 and benchmark mean@n. Not charged to the budget.

    python -m src.evaluate --model <hf dir> --tag <name> [--sets val,math500,...] [--gpus 0,1,...]
                           [--ledger-log runs/<EXP>/eval_gpu.jsonl] [--limit N] [--temperature T --top-p P]

--temperature / --top-p override configs/eval.yaml for analysis runs (e.g. eval at the RL rollout
sampling, temp 1.0 / top_p 1.0); write those to a separate --out-root so the standard evals stay intact.

Prompts are built with src.data.prompt_text (same chat template and system prompt as training);
grading is src.reward.grade. Problems are sharded across one vLLM process per GPU.
Writes eval_results/<EXP>/<tag>/{summary.json, samples_<set>.jsonl} (EXP unset: qwen3-1.7b).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data import ROOT, xdir, as_messages, data_cfg, load_benchmark, load_split, load_yaml, problem_messages, prompt_text, tokenizer


def build_set(name: str, limit: int | None):
    if name == "val":
        df = load_split("val")
        items = [{"id": int(r.orig_idx), "messages": as_messages(r.prompt), "answer": r.ground_truth} for r in df.itertuples()]
    else:
        df = load_benchmark(name)
        items = [{"id": int(r.idx), "messages": problem_messages(r.problem), "answer": r.answer} for r in df.itertuples()]
    return items[:limit] if limit else items


def stop_token_ids() -> list[int]:
    """Stop tokens = eos_token_id list of the prepared base model's generation_config.json, the same
    list vLLM uses in RL rollouts. Qwen3 (src/init_special_tokens.py): <|im_end|>, <|im_start|> (shares
    <|im_end|>'s untrained embedding), <|endoftext|>. Llama 3.2 (src/prepare_llama.py): <|eot_id|>,
    <|end_of_text|> and every special token sharing <|eot_id|>'s untrained embedding."""
    eos = json.loads((ROOT / data_cfg()["model_path"] / "generation_config.json").read_text())["eos_token_id"]
    return [eos] if isinstance(eos, int) else list(eos)


def _worker(gpu: str, model: str, jobs: list, cfg: dict, out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from vllm import LLM, SamplingParams
    stop_ids = stop_token_ids()
    llm = LLM(model=model, dtype="bfloat16", max_model_len=cfg["max_model_len"], seed=cfg["sampling"]["seed"],
              gpu_memory_utilization=cfg["gpu_memory_utilization"], enable_prefix_caching=True)
    s = cfg["sampling"]
    prompts, params = [], []
    for j in jobs:
        prompts.append({"prompt_token_ids": j["prompt_ids"]})     # token ids: no tokenizer-added BOS on top of the template's
        params.append(SamplingParams(n=j["n"], temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_tokens"],
                                     seed=s["seed"] + j["key"], stop_token_ids=stop_ids))
    outs = llm.generate(prompts, params)
    with open(out_path, "w") as f:
        for j, o in zip(jobs, outs):
            f.write(json.dumps({"set": j["set"], "id": j["id"],
                                "responses": [c.text for c in o.outputs],
                                "finish": [c.finish_reason for c in o.outputs],
                                "lengths": [len(c.token_ids) for c in o.outputs]}) + "\n")


def _grade(args):
    from src.reward import grade
    responses, answer = args
    return [grade(r, answer) for r in responses]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", default=None, help="comma list; default all in configs/eval.yaml")
    ap.add_argument("--gpus", default=None, help="e.g. 0,1,2,3; default range(num_gpus)")
    ap.add_argument("--limit", type=int, default=None, help="first N problems per set (smoke tests)")
    ap.add_argument("--n-override", type=int, default=None, help="samples per problem (smoke tests)")
    ap.add_argument("--ledger-log", default=None, help="append an eval GPU-hours row to this JSONL")
    ap.add_argument("--out-root", default=str(xdir("eval_results")))
    ap.add_argument("--temperature", type=float, default=None, help="override eval.yaml sampling (analysis runs only)")
    ap.add_argument("--top-p", type=float, default=None, help="override eval.yaml sampling (analysis runs only)")
    a = ap.parse_args()

    cfg = load_yaml("eval.yaml")
    if a.temperature is not None:
        cfg["sampling"]["temperature"] = a.temperature
    if a.top_p is not None:
        cfg["sampling"]["top_p"] = a.top_p
    sets = a.sets.split(",") if a.sets else list(cfg["sets"])
    gpus = a.gpus.split(",") if a.gpus else [str(i) for i in range(cfg["num_gpus"])]
    model = str(Path(a.model).resolve())
    tok = tokenizer()          # the prepared base's tokenizer + chat template (identical in every checkpoint)
    out = Path(a.out_root) / a.tag
    out.mkdir(parents=True, exist_ok=True)

    data = {s: build_set(s, a.limit) for s in sets}
    jobs = []
    for s in sets:
        n = a.n_override or cfg["sets"][s]
        for k, it in enumerate(data[s]):
            jobs.append({"set": s, "id": it["id"], "n": n, "key": k,
                         "prompt_ids": tok(prompt_text(tok, it["messages"]), add_special_tokens=False)["input_ids"]})
    # round-robin over problems so every GPU gets a mix of sets
    shards = [jobs[i::len(gpus)] for i in range(len(gpus))]

    t0 = time.time()
    ctx = mp.get_context("spawn")
    procs, paths = [], []
    for g, sh in zip(gpus, shards):
        p_out = str(out / f".shard_{g}.jsonl")
        paths.append(p_out)
        p = ctx.Process(target=_worker, args=(g, model, sh, cfg, p_out))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise SystemExit(f"eval worker failed with exit code {p.exitcode}")
    wall = time.time() - t0

    gen = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            gen[(r["set"], r["id"])] = r
        os.remove(p)

    summary = {"model": model, "tag": a.tag, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "sampling": cfg["sampling"], "eval_wall_s": wall, "eval_gpu_hours": wall / 3600 * len(gpus),
               "num_gpus": len(gpus), "limit": a.limit, "sets": {}}
    with ctx.Pool(min(32, os.cpu_count() or 8)) as pool:
        for s in sets:
            items = data[s]
            graded = pool.map(_grade, [(gen[(s, it["id"])]["responses"], it["answer"]) for it in items])
            corr = np.array([[g["correct"] for g in gs] for gs in graded], dtype=float)
            lens = np.array([gen[(s, it["id"])]["lengths"] for it in items], dtype=float)
            trunc = np.array([[f == "length" for f in gen[(s, it["id"])]["finish"]] for it in items], dtype=float)
            n = corr.shape[1]
            summary["sets"][s] = {"n_problems": len(items), "n_samples": n,
                                  f"mean@{n}": float(corr.mean()), f"pass@{n}": float((corr.max(1) > 0).mean()),
                                  "mean_response_tokens": float(lens.mean()), "truncated_frac": float(trunc.mean()),
                                  "no_answer_frac": float(np.mean([[g["extracted"] is None for g in gs] for gs in graded]))}
            with open(out / f"samples_{s}.jsonl", "w") as f:
                for it, gs in zip(items, graded):
                    r = gen[(s, it["id"])]
                    f.write(json.dumps({"id": it["id"], "answer": it["answer"], "correct": [g["correct"] for g in gs],
                                        "extracted": [g["extracted"] for g in gs], "lengths": r["lengths"],
                                        "finish": r["finish"], "responses": r["responses"]}) + "\n")
            print(f"[{a.tag}] {s}: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                for k, v in summary["sets"][s].items()), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if a.ledger_log:
        Path(a.ledger_log).parent.mkdir(parents=True, exist_ok=True)
        with open(a.ledger_log, "a") as f:
            f.write(json.dumps({"timestamp": summary["time"], "event": "eval", "tag": a.tag,
                                "eval_gpu_hours": summary["eval_gpu_hours"], "charged_usd": 0.0}) + "\n")
    print(f"eval wall {wall/60:.1f} min, {summary['eval_gpu_hours']:.2f} GPU-h (not charged)")


if __name__ == "__main__":
    main()
