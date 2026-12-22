"""
Build a smaller SFT set: N rows of data/sft/sft.parquet, drawn at random within each (domain, source)
stratum in proportion to its row share, so the math/code/science mix (70.8 / 20.8 / 8.3) and the
sources within each domain stay as in the full set. Rows, not questions: a math question's 16
responses are drawn independently, so a question can appear with fewer responses.

--finished keeps only rows that show the whole output format, so every row teaches the model to
finish: the response opens <think> and closes it exactly once, has a non-empty answer after it (for math, with a \boxed{}
answer), and prompt + response + end-of-turn token fit in --max-length (16384, sft.sh's
data.max_length) tokenized as scripts/sft_dataset.py does, so training never cuts it. Most
OpenThoughts3 responses are unfinished (README: ~31% of SFT rows pass); the quotas per stratum
are still the full set's row shares, filled from that stratum's passing rows.

    python scripts/build_sft_subset.py [--n 10000] [--seed 0] [--finished]

Output: data/sft_<n/1000>k[_finished]/sft_<n/1000>k[_finished].parquet, the .arrow copy next to it that
scripts/sft_dataset.py memory-maps, and summary.json (rows per stratum). Train on it with
    GPUS=0,1,2,3 CKPT_ROOT=checkpoints/sft_10k_ep1 scripts/sft.sh Qwen3-4B-Base \
        data.train_files=$PWD/data/sft_10k/sft_10k.parquet trainer.total_epochs=1
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/sft/sft.arrow"


def finished_filter(t, args):
    """ok(row, domain): the row's response is complete and fits in max_length as training tokenizes it."""
    from transformers import AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sft_dataset import end_of_turn_token

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eot = end_of_turn_token(tok)
    conv = t["conversations"]

    def ok(i, domain):
        user, assistant = conv[i].as_py()
        r = assistant["value"]
        if not r.lstrip().startswith("<think>") or r.count("</think>") != 1:
            return False
        answer = r.split("</think>", 1)[1].strip()
        if not answer or (domain == "math" and "\\boxed" not in answer):
            return False
        prompt = tok.apply_chat_template([{"role": "user", "content": user["value"]}], add_generation_prompt=True, tokenize=False)
        n = len(tok.encode(prompt, add_special_tokens=False)) + len(tok.encode(r + eot, add_special_tokens=False))
        return n <= args.max_length

    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--finished", action="store_true", help="only rows with the complete format that training sees whole")
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--tokenizer", default=str(ROOT / "models/base_finetuned_models/Qwen3-4B"), help="the training chat template")
    args = p.parse_args()
    tag = (f"sft_{args.n // 1000}k" if args.n % 1000 == 0 else f"sft_{args.n}") + ("_finished" if args.finished else "")
    out_dir = ROOT / "data" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    t = pa.ipc.open_file(pa.memory_map(str(SRC))).read_all()
    keys = [f"{d}|{s}" for d, s in zip(t["domain"].to_pylist(), t["source"].to_pylist())]
    strata = {}
    for i, k in enumerate(keys):
        strata.setdefault(k, []).append(i)
    # largest-remainder quotas, so they sum to n exactly
    exact = {k: args.n * len(v) / len(keys) for k, v in strata.items()}
    quota = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - quota[k], reverse=True)[: args.n - sum(quota.values())]:
        quota[k] += 1

    rng = np.random.default_rng(args.seed)
    take, checked = [], {}
    if args.finished:
        ok = finished_filter(t, args)
    for k in sorted(strata):
        if not args.finished:
            take += rng.choice(strata[k], size=quota[k], replace=False).tolist()
            continue
        got, n = [], 0
        for i in rng.permutation(strata[k]):  # draw in random order until the stratum's quota is filled
            n += 1
            if ok(int(i), k.split("|")[0]):
                got.append(int(i))
                if len(got) == quota[k]:
                    break
        assert len(got) == quota[k], f"{k}: only {len(got)} finished rows for a quota of {quota[k]}"
        take += got
        checked[k] = {"checked": n, "kept": len(got), "pass_rate": round(len(got) / n, 3)}
        print(f"{k}: kept {len(got)} of {n} checked ({len(got) / n:.1%})", flush=True)
    take = rng.permutation(take)
    # row slices, not t.take: take concatenates the 20 GB conversations column and overflows its offsets
    sub = pa.concat_tables([t.slice(int(i), 1) for i in take]).combine_chunks()

    import pyarrow.parquet as pq

    pq.write_table(sub, out_dir / f"{tag}.parquet")
    with pa.OSFile(str(out_dir / f"{tag}.arrow"), "wb") as sink, pa.ipc.new_file(sink, sub.schema) as writer:
        writer.write_table(sub)
    domains = {}
    for k, q in quota.items():
        domains[k.split("|")[0]] = domains.get(k.split("|")[0], 0) + q
    summary = {"source": str(SRC.relative_to(ROOT)), "rows": len(take), "seed": args.seed, "finished_only": args.finished,
               **({"max_length": args.max_length, "filter": checked} if args.finished else {}), "questions": len(set(sub["question_id"].to_pylist())),
               "per_domain": domains, "per_stratum": quota}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
