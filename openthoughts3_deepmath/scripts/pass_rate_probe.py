"""
Measure a model's pass rate on a GRPO training set: ROLLOUTS samples for each of the first N
prompts of a verl RL parquet, graded with the GRPO reward (scripts/deepmath_reward.py), sampled as
the GRPO runs sample (the model's chat template, temperature 0.7, top_p 1, no top_k, prompt +
response <= 32768 tokens). Shows how many groups DAPO filtering would drop, and the per-prompt
pass counts can pre-filter the set.

    python scripts/pass_rate_probe.py <model dir> <parquet> <out dir> [--n-prompts 1024] [--rollouts 16] [--gpus 0,1,...]

Runs one vLLM engine per GPU on a contiguous slice of the prompts (subprocesses of this script,
--shard), then merges. Output in <out dir>:
  rollouts.parquet   one row per rollout: prompt index, rollout, correct, format, length, truncated
  prompts.parquet    one row per prompt: index, ground_truth, n_correct, mean_length, n_truncated
  summary.json       pass-rate histogram, share of groups all correct / all wrong at 8 and at
                     ROLLOUTS rollouts (the 8-rollout figure, from each prompt's first 8, is
                     comparable to the GRPO runs' training/filter_groups metrics)
  shard_<i>.log      each engine's log
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

MAX_LEN = 32768


def run_shard(args):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from deepmath_reward import compute_score

    df = pd.read_parquet(args.parquet).iloc[: args.n_prompts]
    lo = len(df) * args.shard // args.num_shards
    hi = len(df) * (args.shard + 1) // args.num_shards
    df = df.iloc[lo:hi]
    llm = LLM(model=args.model, max_model_len=MAX_LEN, gpu_memory_utilization=0.9, seed=args.shard, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    prompts, params = [], []
    for msgs in df["prompt"]:
        ids = tok.apply_chat_template(list(msgs), add_generation_prompt=True, tokenize=True)
        ids = list(ids["input_ids"]) if isinstance(ids, dict) or hasattr(ids, "keys") else list(ids)
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(
            SamplingParams(n=args.rollouts, temperature=0.7, top_p=1.0, top_k=0, max_tokens=MAX_LEN - len(ids), skip_special_tokens=True)
        )
    outs = llm.generate(prompts, params)
    rows = []
    for (_, row), prompt, out in zip(df.iterrows(), prompts, outs):
        budget = MAX_LEN - len(prompt["prompt_token_ids"])
        for k, o in enumerate(out.outputs):
            n = len(o.token_ids)
            s = compute_score(o.text, row["reward_model"]["ground_truth"], length=n, budget=budget)
            rows.append(
                {"index": int(row["extra_info"]["index"]), "rollout": k, "correct": bool(s["acc"]), "format": bool(s["format"]), "length": n, "truncated": bool(s["truncated"])}
            )
    pd.DataFrame(rows).to_parquet(Path(args.out) / f"rollouts_shard_{args.shard}.parquet", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("parquet")
    p.add_argument("out")
    p.add_argument("--n-prompts", type=int, default=1024)
    p.add_argument("--rollouts", type=int, default=16)
    p.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"))
    p.add_argument("--shard", type=int)
    p.add_argument("--num-shards", type=int)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.shard is not None:
        return run_shard(args)

    gpus = args.gpus.split(",")
    procs = []
    for i, g in enumerate(gpus):
        cmd = [sys.executable, __file__, args.model, args.parquet, args.out, "--n-prompts", str(args.n_prompts), "--rollouts", str(args.rollouts), "--shard", str(i), "--num-shards", str(len(gpus))]
        log = open(out / f"shard_{i}.log", "w")
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": g}, stdout=log, stderr=subprocess.STDOUT))
    codes = [pr.wait() for pr in procs]
    if any(codes):
        sys.exit(f"shard exit codes {codes}; see {out}/shard_*.log")

    r = pd.concat(pd.read_parquet(out / f"rollouts_shard_{i}.parquet") for i in range(len(gpus)))
    r.to_parquet(out / "rollouts.parquet", index=False)
    for i in range(len(gpus)):
        (out / f"rollouts_shard_{i}.parquet").unlink()
    gt = pd.read_parquet(args.parquet).iloc[: args.n_prompts]
    gt = dict(zip(gt["extra_info"].map(lambda e: int(e["index"])), gt["reward_model"].map(lambda m: m["ground_truth"])))
    g = r.groupby("index")
    per = pd.DataFrame({"n_correct": g["correct"].sum(), "mean_length": g["length"].mean(), "n_truncated": g["truncated"].sum()}).reset_index()
    per["ground_truth"] = per["index"].map(gt)
    per.to_parquet(out / "prompts.parquet", index=False)
    first8 = r[r["rollout"] < 8].groupby("index")["correct"].sum()
    R = args.rollouts
    summary = {
        "model": args.model,
        "data": args.parquet,
        "prompts": len(per),
        "rollouts": R,
        "mean_pass_rate": round(r["correct"].mean(), 4),
        "format_rate": round(r["format"].mean(), 4),
        "truncated_rate": round(r["truncated"].mean(), 4),
        "mean_length": round(r["length"].mean(), 1),
        f"all_correct_share_{R}": round((per["n_correct"] == R).mean(), 4),
        f"all_wrong_share_{R}": round((per["n_correct"] == 0).mean(), 4),
        "all_correct_share_8": round((first8 == 8).mean(), 4),
        "all_wrong_share_8": round((first8 == 0).mean(), 4),
        "n_correct_histogram": {int(k): int(v) for k, v in per["n_correct"].value_counts().sort_index().items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
