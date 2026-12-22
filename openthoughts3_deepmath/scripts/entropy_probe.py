"""
Teacher-forced confidence probe for SFT checkpoints: does the model's next-token distribution
sharpen right after an epoch boundary (when it starts revisiting training rows)?

For each checkpoint, two token sets are scored (response tokens only, as in val/loss):
  val   every row of data/validation (held out), tokenized as scripts/sft_dataset.py does
        (prompt + response + end-of-turn, cut at --max-length), so nll matches the trainer's val/loss
  self  the checkpoint's own format-check samples (probes/format_check/<name>/samples.jsonl), i.e.
        the text it actually generates, if that file exists
and per token: nll of the target, entropy of the full distribution (temperature 1), the top-1
probability, and whether top-1 is the target. Reported as token-weighted means per domain and
overall, plus the nll of the tokens where top-1 is wrong (confidence on mistakes).

    python scripts/entropy_probe.py <name>=<hf dir> [<name>=<hf dir> ...] --out probes/entropy [--gpu 5]

Writes <out>/<name>.json per checkpoint (skipped if present) and prints a table.
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="name=hf_dir")
    p.add_argument("--out", type=Path, default=ROOT / "probes/entropy")
    p.add_argument("--gpu")
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--self-max-length", type=int, default=32768)
    p.add_argument("--tokenizer", default=str(ROOT / "models/base_finetuned_models/Qwen3-4B"), help="the training chat template")
    args = p.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    args.out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sft_dataset import end_of_turn_token

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eot = end_of_turn_token(tok)

    def encode(user, response, max_len):
        prompt = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
        pi = tok.encode(prompt, add_special_tokens=False)
        ri = tok.encode(response + eot, add_special_tokens=False)
        return (pi + ri)[:max_len], len(pi)

    val = pd.read_parquet(ROOT / "data/validation/validation.parquet")
    val_items = [(*encode(c[0]["value"], c[1]["value"], args.max_length), dom) for c, dom in zip(val.conversations, val.domain)]
    questions = {q: c[0]["value"] for q, c in zip(val.question_id, val.conversations)}

    @torch.no_grad()
    def score(model, items):
        keys = ["nll", "entropy", "top1_prob", "top1_correct", "wrong_nll"]
        acc = {}
        for ids, n_prompt, dom in items:
            x = torch.tensor([ids], device="cuda")
            h = model.model(input_ids=x).last_hidden_state[0, n_prompt - 1 : -1]  # positions predicting the response tokens
            tgt = x[0, n_prompt:]
            s = {k: 0.0 for k in keys}
            n_wrong = 0
            for i in range(0, len(tgt), 2048):
                logits = model.lm_head(h[i : i + 2048]).float()
                lp = torch.log_softmax(logits, -1)
                t = tgt[i : i + 2048]
                nll = -lp.gather(1, t[:, None])[:, 0]
                p = lp.exp()
                top_p, top_i = p.max(-1)
                wrong = top_i != t
                s["nll"] += nll.sum().item()
                s["entropy"] += -(p * lp).sum(-1).sum().item()
                s["top1_prob"] += top_p.sum().item()
                s["top1_correct"] += (~wrong).sum().item()
                s["wrong_nll"] += nll[wrong].sum().item()
                n_wrong += wrong.sum().item()
            for d in (dom, "overall"):
                a = acc.setdefault(d, {**{k: 0.0 for k in keys}, "tokens": 0, "wrong_tokens": 0, "rows": 0})
                for k in keys:
                    a[k] += s[k]
                a["tokens"] += len(tgt)
                a["wrong_tokens"] += n_wrong
                a["rows"] += 1
        out = {}
        for d, a in acc.items():
            out[d] = {k: round(a[k] / a["tokens"], 4) for k in ["nll", "entropy", "top1_prob", "top1_correct"]}
            out[d]["wrong_nll"] = round(a["wrong_nll"] / max(a["wrong_tokens"], 1), 4)
            out[d].update(tokens=a["tokens"], rows=a["rows"])
        return out

    rows = []
    for spec in args.models:
        name, path = spec.split("=", 1)
        f = args.out / f"{name}.json"
        if not f.exists():
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda().eval()
            res = {"model": path, "val": score(model, val_items)}
            samples = ROOT / "probes/format_check" / name / "samples.jsonl"
            if samples.exists():
                ss = [json.loads(l) for l in open(samples)]
                res["self"] = score(model, [(*encode(questions[s["question_id"]], s["text"], args.self_max_length), s["domain"]) for s in ss])
            f.write_text(json.dumps(res, indent=1))
            del model
            torch.cuda.empty_cache()
        res = json.loads(f.read_text())
        rows.append((name, res))
        print(f"{name}: done", flush=True)

    print(f"\n{'checkpoint':45s} {'set':4s} {'nll':>7s} {'entropy':>8s} {'top1_p':>7s} {'top1_acc':>8s} {'wrong_nll':>9s}")
    for name, res in rows:
        for st in ("val", "self"):
            if st in res:
                o = res[st]["overall"]
                print(f"{name:45s} {st:4s} {o['nll']:7.4f} {o['entropy']:8.4f} {o['top1_prob']:7.4f} {o['top1_correct']:8.4f} {o['wrong_nll']:9.4f}")


if __name__ == "__main__":
    main()
