"""Give the base model's untrained <think>/</think> tokens distinct starting embeddings.

    python -m src.init_special_tokens      # data.yaml original_model_path -> model_path
    EXP=qwen3-4b python -m src.init_special_tokens   # models/Qwen3-4B-Base -> models/Qwen3-4B-Base-init

Why: in Qwen3-1.7B-Base the embedding rows of <|im_start|>, <|im_end|>, <think> and </think> are
one identical, untrained placeholder vector (these tokens only appear in post-training data).
Embeddings are tied, so the model cannot assign these tokens different probabilities, and a short
budget-limited SFT run cannot separate them (observed after SFT: P(<think>) ~= P(</think>) ~=
P(<|im_end|>) ~= 0.3 right after the prompt; ~25% empty responses). See reports/qwen3-1.7b/special_tokens_init.json.

What: only <think> and </think> are changed, each set to the mean embedding of the ordinary BPE
pieces of its text ("<th","ink",">" and "</","think",">"), the usual initialisation for
new/untrained tokens. Every other weight is copied unchanged.
  * <think>/</think> never occur in prompts, so the patched model reads every prompt exactly as the
    original base does; only the output scores of these two tokens change.
  * <|im_start|>/<|im_end|> are deliberately left as the shared placeholder: they occur in every
    prompt, and patching them changed base behaviour (tested: val mean@8 0.231 -> 0.184, MATH-500
    0.549 -> 0.401). As outputs they stay indistinguishable, so generation stops on either one
    (both mean "end of turn"): the generation config, vLLM eval and RL rollouts stop on
    <|im_end|>, <|im_start|> and <|endoftext|>.
Both arms (SFT and RL) start from this checkpoint.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

from src.data import ROOT, data_cfg, xdir

SRC = ROOT / data_cfg()["original_model_path"]
DST = ROOT / data_cfg()["model_path"]
TOKENS = ["<think>", "</think>"]
PLACEHOLDER_REF = "<|im_end|>"          # untouched; used to check the patched rows were the placeholder
KEY = "model.embed_tokens.weight"


def main():
    tok = AutoTokenizer.from_pretrained(SRC)
    assert json.loads((SRC / "config.json").read_text()).get("tie_word_embeddings"), \
        "untied embeddings: lm_head rows would need the same treatment; refusing"
    shards = sorted(SRC.glob("model*.safetensors"))
    sd, meta, owner = {}, {}, {}
    for sh in shards:
        with safe_open(str(sh), "pt") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
                owner[k] = sh.name
            meta[sh.name] = f.metadata()
    E = sd[KEY]
    Ef = E.float()
    ids = [tok.convert_tokens_to_ids(t) for t in TOKENS]

    placeholder = Ef[tok.convert_tokens_to_ids(PLACEHOLDER_REF)]
    identical = (Ef == placeholder).all(dim=1)
    report = {"source": str(SRC.relative_to(ROOT)), "tokens": {}, "n_vocab_rows_equal_to_placeholder": int(identical.sum()),
              "mean_row_norm": float(Ef.norm(dim=1).mean())}
    for t, i in zip(TOKENS, ids):
        # "is the untrained placeholder": exact in 1.7B; in 4B the placeholder rows differ in 1 of 2560
        # dims by bf16 rounding (rel. diff 4e-5), so compare with a tolerance
        rel = float((Ef[i] - placeholder).norm() / placeholder.norm())
        assert rel < 1e-3, f"{t} is not the shared placeholder row (rel diff {rel:.2e}); refusing to overwrite"
        # plain BPE split, bypassing the added-token table (<think> is an added, non-special token)
        pieces = [x.id for x in tok.backend_tokenizer.model.tokenize(t)]
        assert i not in pieces and len(pieces) > 1
        new = Ef[pieces].mean(0)
        E[i] = new.to(E.dtype)
        report["tokens"][t] = {"id": i, "pieces": tok.convert_ids_to_tokens(pieces), "old_norm": float(placeholder.norm()),
                               "old_rel_diff_to_placeholder": rel,
                               "new_norm": float(new.norm())}
    allt = TOKENS + ["<|im_end|>", "<|im_start|>"]
    R = E[[tok.convert_tokens_to_ids(t) for t in allt]].float()
    cos = torch.nn.functional.cosine_similarity(R[:, None], R[None], dim=-1)
    report["pairwise_cosine_after"] = {f"{a}|{b}": round(float(cos[x, y]), 4)
                                       for x, a in enumerate(allt) for y, b in enumerate(allt) if x < y}

    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    for sh in shards:
        save_file({k: v for k, v in sd.items() if owner[k] == sh.name}, str(DST / sh.name),
                  metadata=meta[sh.name] or {"format": "pt"})
    for f in SRC.iterdir():
        if f.name in {sh.name for sh in shards} | {"generation_config.json"} or f.name.startswith("."):
            continue
        if f.is_file():
            shutil.copy(f, DST / f.name)
    g = json.loads((SRC / "generation_config.json").read_text())
    g["eos_token_id"] = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|im_start|>", "<|endoftext|>")]
    (DST / "generation_config.json").write_text(json.dumps(g, indent=2))

    # sanity: nothing but the four rows changed
    changed, diff_rows = [], []
    for sh in shards:
        with safe_open(str(sh), "pt") as a, safe_open(str(DST / sh.name), "pt") as b:
            changed += [k for k in a.keys() if not torch.equal(a.get_tensor(k), b.get_tensor(k))]
            if KEY in a.keys():
                diff_rows = (a.get_tensor(KEY) != b.get_tensor(KEY)).any(dim=1).nonzero().flatten().tolist()
    assert changed == [KEY] and sorted(diff_rows) == sorted(ids), (changed, diff_rows)
    report["changed_tensors"] = changed
    report["changed_rows"] = diff_rows
    report["output"] = str(DST.relative_to(ROOT))
    xdir("reports").mkdir(parents=True, exist_ok=True)
    (xdir("reports") / "special_tokens_init.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
