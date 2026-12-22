"""
Format check for an SFT checkpoint, run before the full evals: does the model produce the
trained output format, or is it too early in training for its eval scores to mean anything?

Samples the first --math/--code/--science questions of data/validation (held out from SFT and
RL), --n samples each, with the eval settings (the model's chat template, temperature 0.7,
prompt + output <= 32768 tokens), and measures per sample:
  opens     the response starts with <think>
  closes    it contains </think>
  stops     it ends on its own (end-of-turn token), not at the length cap
  finished  closes and stops
  empty     at most 2 tokens (the end-of-turn token straight away)
  boxed     a math response that finishes with a \\boxed{} answer
The checkpoint passes when opens >= --min-opens, finished >= --min-finished and
empty <= --max-empty (defaults calibrated on the main 400K-row SFT run: see README).

    python scripts/format_check.py <hf model dir> <out dir> [--gpu 5]

Output in <out dir>: samples.jsonl (every response with its flags) and summary.json (rates,
per domain, and pass). Exit code 0 when it passes, 3 when it fails.
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_LEN = 32768


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for the vLLM engine")
    p.add_argument("--math", type=int, default=24)
    p.add_argument("--code", type=int, default=4)
    p.add_argument("--science", type=int, default=4)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--min-opens", type=float, default=0.95)
    p.add_argument("--min-finished", type=float, default=0.5)
    p.add_argument("--max-empty", type=float, default=0.05)
    args = p.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]  # ninja for vLLM kernel builds
    args.out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from vllm import LLM, SamplingParams

    d = pd.read_parquet(ROOT / "data/validation/validation.parquet")
    rows = pd.concat([d[d.domain == "math"].head(args.math), d[d.domain == "code"].head(args.code), d[d.domain == "science"].head(args.science)])
    llm = LLM(model=args.model, max_model_len=MAX_LEN, gpu_memory_utilization=0.9, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": c[0]["value"]}], add_generation_prompt=True, tokenize=False) for c in rows.conversations]
    params = [SamplingParams(n=args.n, temperature=0.7, top_p=1.0, max_tokens=MAX_LEN - len(tok(pr)["input_ids"])) for pr in prompts]
    outs = llm.generate(prompts, params)

    samples = []
    for r, o in zip(rows.itertuples(), outs):
        for k, c in enumerate(o.outputs):
            t = c.text
            s = {"domain": r.domain, "question_id": r.question_id, "sample": k, "tokens": len(c.token_ids),
                 "opens": t.lstrip().startswith("<think>"), "closes": "</think>" in t, "stops": c.finish_reason == "stop",
                 "empty": len(c.token_ids) <= 2}
            s["finished"] = s["closes"] and s["stops"]
            s["boxed"] = r.domain == "math" and s["finished"] and "\\boxed" in t.split("</think>")[-1]
            samples.append({**s, "text": t})
    with open(args.out / "samples.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")

    def rates(ss):
        keys = ["opens", "closes", "stops", "finished", "empty"]
        r = {k: round(sum(s[k] for s in ss) / len(ss), 3) for k in keys}
        math = [s for s in ss if s["domain"] == "math"]
        if math:
            r["boxed_math"] = round(sum(s["boxed"] for s in math) / len(math), 3)
        r["mean_tokens"] = round(sum(s["tokens"] for s in ss) / len(ss))
        r["samples"] = len(ss)
        return r

    overall = rates(samples)
    passed = overall["opens"] >= args.min_opens and overall["finished"] >= args.min_finished and overall["empty"] <= args.max_empty
    summary = {"model": args.model, "overall": overall,
               "per_domain": {dm: rates([s for s in samples if s["domain"] == dm]) for dm in ("math", "code", "science")},
               "thresholds": {"min_opens": args.min_opens, "min_finished": args.min_finished, "max_empty": args.max_empty},
               "pass": passed}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    sys.exit(0 if passed else 3)


if __name__ == "__main__":
    main()
