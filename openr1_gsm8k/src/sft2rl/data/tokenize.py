"""Tokenize the split into input_ids + completion-only labels.

We render each conversation with the model's ChatML template, tokenize the full
string with offset mapping, then supervise (set labels) only the tokens whose
characters fall inside an assistant turn's content..<|im_end|> span. Everything
else (system/user text and the role headers) is masked to -100.

Using offset mapping against the *single* rendered string avoids piece-wise
tokenization boundary artifacts and naturally handles multi-turn conversations.

Run once after split.py:
    python -m sft2rl.data.tokenize --config configs/sft/base.yaml
"""

from __future__ import annotations

import argparse
import json
import os

from datasets import load_from_disk
from transformers import AutoTokenizer

from ..chatml import attach_chatml
from ..config import load_config

IM_END = "<|im_end|>"


def _assistant_spans(full_text: str, messages: list[dict]) -> list[tuple[int, int]]:
    """Char spans (start, end) of assistant content including the closing <|im_end|>."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for m in messages:
        marker = f"<|im_start|>{m['role']}\n"
        start = full_text.find(marker, cursor)
        if start == -1:
            # Header not where expected (unusual template path); skip safely.
            continue
        content_start = start + len(marker)
        end = full_text.find(IM_END, content_start)
        content_end = (end + len(IM_END)) if end != -1 else len(full_text)
        if m["role"] == "assistant":
            spans.append((content_start, content_end))
        cursor = content_end
    return spans


def build_example(example, tokenizer, max_len, messages_col, supervise="completion"):
    messages = [
        {"role": m["role"], "content": m["content"]} for m in example[messages_col]
    ]
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    if supervise == "full":
        # Paper behavior: supervise the whole rendered sequence (no masking).
        labels = list(input_ids)
    else:
        spans = _assistant_spans(full_text, messages)
        labels = [-100] * len(input_ids)
        for i, (s, e) in enumerate(offsets):
            if e <= s:  # zero-width (e.g. control) tokens
                continue
            for (ss, ee) in spans:
                if s >= ss and e <= ee:
                    labels[i] = input_ids[i]
                    break

    pre_trunc = len(input_ids)
    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    n_label = sum(1 for x in labels if x != -100)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "length": len(input_ids),
        "n_label_tokens": n_label,
        # Rendered length BEFORE truncation, so drop_overlong can filter on it.
        "pre_trunc_length": pre_trunc,
    }


def _tokenize_split(split_in, split_out, tokenizer, cfg):
    ds = load_from_disk(split_in)
    cols_to_remove = [c for c in ds.column_names if c != cfg.data.source_column]
    ds = ds.map(
        build_example,
        fn_kwargs={
            "tokenizer": tokenizer,
            "max_len": cfg.data.max_seq_len,
            "messages_col": cfg.data.messages_column,
            "supervise": cfg.data.supervise,
        },
        remove_columns=cols_to_remove,
        num_proc=cfg.data.num_proc,
        desc=f"tokenize {os.path.basename(split_in)}",
    )
    max_len = cfg.data.max_seq_len
    # Drop, rather than truncate, anything that does not fit. A truncated long-CoT
    # trace loses its \boxed{} answer and its <|im_end|>, teaching "never stop".
    if getattr(cfg.data, "drop_overlong", False):
        before = len(ds)
        ds = ds.filter(lambda n: n <= max_len, input_columns=["pre_trunc_length"],
                       num_proc=cfg.data.num_proc)
        dropped = before - len(ds)
        print(f"  drop_overlong: dropped {dropped}/{before} "
              f"({100.0 * dropped / max(1, before):.2f}%) examples over {max_len} tokens")
    else:
        n_trunc = sum(1 for n in ds["pre_trunc_length"] if n > max_len)
        if n_trunc:
            print(f"  truncated {n_trunc}/{len(ds)} "
                  f"({100.0 * n_trunc / len(ds):.2f}%) examples at {max_len} tokens")

    # Drop examples with no supervised tokens (e.g. assistant turn fully truncated).
    before = len(ds)
    ds = ds.filter(lambda n: n > 0, input_columns=["n_label_tokens"], num_proc=cfg.data.num_proc)
    dropped = before - len(ds)
    if dropped:
        print(f"  dropped {dropped} examples with 0 supervised tokens")

    # pre_trunc_length has served its purpose; keeping it would leak an unexpected
    # column into the collator.
    ds = ds.remove_columns("pre_trunc_length")
    ds.save_to_disk(split_out)
    return ds


def _source_stats(ds, source_col):
    """Per-source totals (examples / input tokens / label tokens)."""
    stats: dict[str, dict] = {}
    sources = ds[source_col]
    lengths = ds["length"]
    labels = ds["n_label_tokens"]
    for s, ln, lab in zip(sources, lengths, labels):
        d = stats.setdefault(s, {"examples": 0, "input_tokens": 0, "label_tokens": 0})
        d["examples"] += 1
        d["input_tokens"] += int(ln)
        d["label_tokens"] += int(lab)
    return dict(sorted(stats.items(), key=lambda kv: -kv[1]["examples"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.path)
    if cfg.model.chat_template == "chatml":
        attach_chatml(tokenizer)
        print("Attached ChatML template (base model); EOS -> <|im_end|>")
    os.makedirs(cfg.data.tokenized_dir, exist_ok=True)

    for name in ("train", "val"):
        split_in = os.path.join(cfg.data.splits_dir, name)
        split_out = os.path.join(cfg.data.tokenized_dir, name)
        print(f"Tokenizing {name} ...")
        ds = _tokenize_split(split_in, split_out, tokenizer, cfg)
        print(f"  {name}: {len(ds):,} examples -> {split_out}")
        # Per-source stats for both splits. train_stats.json gives the true data
        # mixture used to weight the overall (stratified) validation loss; val_stats
        # documents the val composition.
        stats = _source_stats(ds, cfg.data.source_column)
        with open(os.path.join(cfg.data.tokenized_dir, f"{name}_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print(f"  wrote {name}_stats.json ({len(stats)} sources)")


if __name__ == "__main__":
    main()
