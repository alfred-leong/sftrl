"""Produce a standalone policy model dir for GRPO hand-off / eval.

Two modes:
  * with --adapter: merge a LoRA checkpoint into the base weights (p50/p100).
  * without --adapter: just re-save the base (p00), so every SFT-dose point is a
    self-contained dir with an identical tokenizer + EOS setup.

--chat_template chatml attaches the paper's ChatML template AND retargets EOS to
<|im_end|> on the tokenizer AND the model config/generation_config. This is REQUIRED
for the base-model runs: vLLM (trl colocate) reads the stop token from the model
dir's config, so without it generation never terminates on <|im_end|>.

    python -m sft2rl.merge --base /external2/.../Qwen3-4B-Base \
        --out /external2/.../merged/qwen3base-p00 --chat_template chatml
    python -m sft2rl.merge --base /external2/.../Qwen3-4B-Base \
        --adapter runs-qwen3base/seed1/checkpoint-final \
        --out /external2/.../merged/qwen3base-p100 --chat_template chatml
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .chatml import attach_chatml, sync_model_eos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base model path")
    ap.add_argument("--adapter", default=None, help="LoRA checkpoint dir (optional)")
    ap.add_argument("--out", required=True, help="output dir for the standalone model")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--chat_template", default=None,
                    help="'chatml' -> attach ChatML template + retarget EOS to <|im_end|>")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    print(f"Loading base {args.base}")
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype)

    if args.adapter:
        from peft import PeftModel

        # Read the adapter contract before constructing PeftModel.  A LoRA adapter
        # targeting lm_head contains only its low-rank delta, so merging it into the
        # base model's tied head would also mutate embed_tokens.  Clone first, just as
        # modeling.add_lora did before training, so the standalone policy retains an
        # independent output head.
        acfg = os.path.join(args.adapter, "adapter_config.json")
        adapter_cfg = {}
        if os.path.exists(acfg):
            with open(acfg) as f:
                adapter_cfg = json.load(f)
        trained = adapter_cfg.get("modules_to_save") or []
        targets = adapter_cfg.get("target_modules") or []
        targets_lm_head = not isinstance(targets, str) and "lm_head" in targets
        trains_lm_head = any("lm_head" in m for m in trained) or targets_lm_head
        if trains_lm_head and getattr(model.config, "tie_word_embeddings", False):
            head = model.get_output_embeddings()
            if head is None:
                raise SystemExit("adapter trains lm_head but base model has no output embeddings")
            head.weight = torch.nn.Parameter(head.weight.detach().clone())
            model.config.tie_word_embeddings = False
            if hasattr(model, "generation_config"):
                model.generation_config.tie_word_embeddings = False
            # PEFT reads this Transformers save hint when deciding whether an adapter
            # targets a tied layer.  The output weight was just cloned, so keep the
            # hint in sync with the actual storage relationship.
            model._tied_weights_keys = []
            print("Untied lm_head from embed_tokens before loading output-head adapter.")

        print(f"Loading + merging adapter {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()

        # The cloned/loaded output head must be independent when it was trained in
        # either form.  Fail loudly instead of writing an artifact whose head gets
        # silently re-tied to the base embeddings on reload.
        if trains_lm_head:
            head = model.get_output_embeddings()
            emb = model.get_input_embeddings()
            if head is not None:
                if emb is not None and head.weight.data_ptr() == emb.weight.data_ptr():
                    # Still sharing storage -> the trained head did not survive the
                    # merge. Fail loudly: silently shipping the base head would make
                    # every downstream number look plausible and be wrong.
                    raise SystemExit(
                        "adapter trains lm_head but after merge_and_unload "
                        "lm_head still shares storage with embed_tokens -- the trained "
                        "output layer cannot be saved safely. Refusing to write a model "
                        "whose head is silently the base one.")
                model.config.tie_word_embeddings = False
                if hasattr(model, "generation_config"):
                    model.generation_config.tie_word_embeddings = False
                print("Adapter trained lm_head; keeping it untied for serialization.")

    # Tokenizer: prefer the adapter's (carries any SFT-side template) else the base.
    tok = AutoTokenizer.from_pretrained(args.adapter or args.base)
    if args.chat_template == "chatml":
        attach_chatml(tok)
        sync_model_eos(model, tok)
        print("Attached ChatML + synced EOS -> <|im_end|>")

    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print(f"Wrote standalone model to {args.out}")


if __name__ == "__main__":
    main()
