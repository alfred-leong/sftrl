"""
Rollout length probe: sample a model on the first --prompts rows of a verl RL parquet as GRPO would (chat template,
temperature 0.7, top_p 1, --n samples per prompt, up to --max-tokens), score each sample with scripts/dapo_v2_reward.py,
and save per-sample (prompt index, length, finish reason, acc, format) to --out (jsonl). One process per GPU: run it
with --shard i --num-shards k on k GPUs, then summarise with --summarise <jsonl...>.

    CUDA_VISIBLE_DEVICES=0 python scripts/rollout_length_probe.py --model <hf dir> --data data/dapo17k/grpo_dapo17k.parquet \
        --shard 0 --num-shards 4 --out x.0.jsonl
    python scripts/rollout_length_probe.py --summarise x.*.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def summarise(files):
    import numpy as np

    rows = [json.loads(l) for f in files for l in open(f)]
    L = np.array([r["length"] for r in rows])
    acc = np.array([r["acc"] for r in rows])
    trunc = np.array([r["truncated"] for r in rows])
    fmt = np.array([r["format"] for r in rows])
    print(f"samples {len(rows)} ({len({r['idx'] for r in rows})} prompts)  acc {100*acc.mean():.1f}%  "
          f"no answer {100*(1-fmt).mean():.1f}%  truncated {100*trunc.mean():.1f}%")
    print(f"length mean {L.mean():.0f}  median {np.median(L):.0f}  p75 {np.percentile(L, 75):.0f}  "
          f"p90 {np.percentile(L, 90):.0f}  p95 {np.percentile(L, 95):.0f}")
    for name, m in [("correct", acc == 1), ("wrong answer", (acc == 0) & (fmt == 1)), ("no answer", fmt == 0)]:
        if m.any():
            print(f"  {name:12s} n {m.sum():5d}  median {np.median(L[m]):6.0f}  mean {L[m].mean():6.0f}")
    print("  cap -> share of samples cut off / share of correct answers lost / group-filter outcome")
    by = {}
    for r in rows:
        by.setdefault(r["idx"], []).append(r)
    for cap in [8192, 12288, 16384, 20480, 24576, 28672, 32768]:
        cut = (L > cap).mean()
        lost = ((L > cap) & (acc == 1)).sum() / max(1, acc.sum())
        # under the cap, a sample longer than it would be truncated (acc 0); share of prompts whose group keeps signal
        mixed = np.mean([0 < sum(r["acc"] == 1 and r["length"] <= cap for r in g) < len(g) for g in by.values()])
        print(f"    {cap:6d}: cut {100*cut:5.1f}%  correct lost {100*lost:5.1f}%  groups with mixed outcome {100*mixed:5.1f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model")
    p.add_argument("--data", default="data/dapo17k/grpo_dapo17k.parquet")
    p.add_argument("--prompts", type=int, default=256)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--out")
    p.add_argument("--summarise", nargs="+")
    args = p.parse_args()
    if args.summarise:
        return summarise(args.summarise)

    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from dapo_v2_reward import compute_score

    df = pd.read_parquet(args.data).iloc[: args.prompts]
    idx = [i for i in range(len(df)) if i % args.num_shards == args.shard]
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template(list(df.prompt.iloc[i]), add_generation_prompt=True, tokenize=False) for i in idx]
    llm = LLM(args.model, max_model_len=args.max_model_len, gpu_memory_utilization=0.85, seed=args.shard,
              enable_prefix_caching=True)
    # as training: each sample may use min(max_tokens, max_model_len - prompt length) tokens
    lens = [len(tok(x, add_special_tokens=False).input_ids) for x in prompts]
    sps = [SamplingParams(n=args.n, temperature=0.7, top_p=1.0, max_tokens=min(args.max_tokens, args.max_model_len - n))
           for n in lens]
    outs = llm.generate(prompts, sps)
    with open(args.out, "w") as f:
        for i, o in zip(idx, outs):
            gt = df.reward_model.iloc[i]["ground_truth"]
            budget = min(args.max_tokens, args.max_model_len - len(o.prompt_token_ids))
            for c in o.outputs:
                s = compute_score(c.text, gt, len(c.token_ids), budget)
                f.write(json.dumps({"idx": i, "length": len(c.token_ids), "finish": c.finish_reason, **s}) + "\n")


if __name__ == "__main__":
    main()
