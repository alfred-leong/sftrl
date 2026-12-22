"""Phase 1 gate: prove a merged checkpoint is correct, without needing the author's eval.

Three checks, all self-contained:
  1. embed_tokens is BIT-IDENTICAL to the base model. The SFT recipe freezes input
     embeddings, so any difference means the lm_head LoRA delta leaked into the tied
     embedding tensor.
  2. lm_head DIFFERS from base embed_tokens, and is materialised in the checkpoint.
     Equality would mean the trained head was dropped and silently re-tied on load.
  3. Merged-model logits match base+adapter-applied-at-runtime -- merging changed the
     weights but not the function. Compared by argmax agreement and KL, NOT by absolute
     logit delta: the artifact is stored bf16 while the reference computes in fp32, and
     that rounding alone moves logits by ~1.1 (verified once on ck11, where an fp32
     merge reproduces the reference to 2.4e-04 and KL 5.5e-07). Absolute-delta gating
     would fail every correct bf16 merge.

    python scripts/math_gsm/verify_merge.py --base .../base-model \
        --adapter .../adapters/ck11 --merged .../merged/ck11
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = ["Question: Natalia sold clips to 48 friends. How many in total?\nAnswer:",
           "Question: What is 17 x 23?\nAnswer:",
           "Step 1: compute the sum."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--adapter", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--max_kl", type=float, default=5e-2)
    ap.add_argument("--margin", type=float, default=1.0,
                    help="only positions whose reference top-2 logit gap exceeds this "
                         "are argmax-checked; bf16 storage moves logits by ~1.1, so at a "
                         "near-tie the argmax is a coin toss and says nothing about the merge")
    a = ap.parse_args()
    ok = True

    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    merged = AutoModelForCausalLM.from_pretrained(a.merged, dtype=torch.float32)

    be, me = base.get_input_embeddings().weight, merged.get_input_embeddings().weight
    same_emb = torch.equal(be, me)
    print(f"[1] embed_tokens identical to base : {same_emb}"
          f"   (max|delta| = {(be - me).abs().max().item():.3e})")
    ok &= same_emb

    mh = merged.get_output_embeddings().weight
    d = (mh - me).abs().max().item()
    keys = []
    with safe_open(Path(a.merged) / "model.safetensors", framework="pt") as f:
        keys = list(f.keys())
    on_disk = any("lm_head" in k for k in keys)
    tie = json.loads((Path(a.merged) / "config.json").read_text()).get("tie_word_embeddings")
    print(f"[2] lm_head differs from embeddings: {d > 0}   (max|delta| = {d:.3e})")
    print(f"    lm_head.weight in safetensors  : {on_disk}   config.tie_word_embeddings = {tie}")
    ok &= (d > 0) and on_disk and tie is False

    from peft import PeftModel
    runtime = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32), a.adapter).eval()
    tok = AutoTokenizer.from_pretrained(a.merged)
    worst_kl, bad, decisive = 0.0, 0, 0
    with torch.no_grad():
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt")
            lm, lr = merged(**ids).logits[0], runtime(**ids).logits[0]
            worst_kl = max(worst_kl, torch.nn.functional.kl_div(
                lm.log_softmax(-1), lr.log_softmax(-1),
                log_target=True, reduction="batchmean").abs().item())
            t2 = lr.topk(2, dim=-1).values
            firm = (t2[:, 0] - t2[:, 1]) > a.margin       # reference is not on a knife edge
            decisive += int(firm.sum())
            bad += int((lm.argmax(-1)[firm] != lr.argmax(-1)[firm]).sum())
    good = bad == 0 and worst_kl <= a.max_kl
    print(f"[3] logits match base+adapter@runtime: {good}"
          f"   (argmax mismatches at decisive positions {bad}/{decisive}, "
          f"max KL = {worst_kl:.3e}, cap {a.max_kl})")
    ok &= good

    print("\nRESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
