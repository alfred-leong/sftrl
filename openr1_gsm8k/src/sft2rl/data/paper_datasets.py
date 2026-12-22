"""Build the SFT split (messages + source) from the balance-budget paper datasets.

Immediate scope: **math (GSM8K) + instruction-following**. Produces the same
``{train,val}`` DatasetDict layout that ``tokenize.py`` consumes (columns:
``messages`` conversational + ``source``), written to ``cfg.data.splits_dir``.
Then tokenize (with ChatML attached) via::

    python -m sft2rl.data.paper_datasets --config configs/sft/qwen3base/base.yaml
    python -m sft2rl.data.tokenize        --config configs/sft/qwen3base/base.yaml

Math SFT rows are EXPANDED one-per-correct-solution (paper behavior): 7,473 gsm8k
prompts -> ~67,855 examples. Instruction rows map 1:1 (~29,980).
"""

from __future__ import annotations

import argparse
import logging
import os
import random

from datasets import Dataset, load_dataset

from ..config import load_config
from ..paper_prompts import (
    GSM8K_USER,
    MATH_INSTRUCTION,
    OPENR1_SYSTEM,
    SYSTEM_MESSAGE_GSM8K,
    SYSTEM_MESSAGE_INSTRUCTION_FOLLOWING,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("sft2rl.data.paper_datasets")

DS_GSM8K_SFT = "mohit-raghavendra/gsm8k-gpt4ogenerations"
DS_TULUIF_SFT = "allenai/tulu-3-sft-personas-instruction-following"
DS_NUMINA_COT = "AI-MO/NuminaMath-CoT"
# Study E: long-CoT R1 traces, pre-filtered upstream to <=8192 DeepSeek tokens. NOT
# under the open-r1 org -- `open-r1/OpenR1-Math-46k-8192` does not exist.
DS_OPENR1_MATH = "Elliott/Openr1-Math-46k-8192"
# NuminaMath-CoT is 860k rows; cap to a run size comparable to the IF study (~30k ex).
NUMINA_CAP = 30000
# Char cap on the rendered user+solution so it fits max_seq_len 1024 tokens INTACT — a
# truncated math solution loses its trailing \boxed{} answer (and never emits <|im_end|>),
# which would poison both the reward format and the termination signal. ~3200 chars ≈ 865
# Qwen tokens, leaving headroom for the ChatML wrapper.
NUMINA_MAX_CHARS = 3200


def _force_anonymous_hf() -> None:
    """The box's cached HF token is malformed and 401s even public datasets."""
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    open("/tmp/empty_hf_token", "w").close()
    os.environ["HF_TOKEN_PATH"] = "/tmp/empty_hf_token"


def _msg(system, user, assistant):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def _msg_no_system(user, assistant):
    """2-turn conversation (no system role) — matches the DeepScaleR RL rollout format
    in rl/data.py (user-only prompt + MATH_INSTRUCTION), so SFT teaches exactly the
    format GRPO will roll out."""
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def load_gsm8k_rows(limit=None):
    ds = load_dataset(DS_GSM8K_SFT, split="train")
    rows = []
    for ex in ds:
        prompt = (ex.get("prompt") or "").strip()
        corrects = ex.get("correct") or []
        if not prompt or not corrects:
            continue
        user = GSM8K_USER.format(question=prompt)
        for sol in corrects:
            sol = (sol or "").strip()
            if not sol:
                continue
            rows.append({"messages": _msg(SYSTEM_MESSAGE_GSM8K, user, sol),
                         "source": "math"})
        if limit and len(rows) >= limit:
            break
    log.info("gsm8k SFT: %d examples (expanded per correct)", len(rows))
    return rows


def load_tuluif_rows(limit=None):
    ds = load_dataset(DS_TULUIF_SFT, split="train")
    rows = []
    for ex in ds:
        prompt = (ex.get("prompt") or "").strip()
        msgs = ex.get("messages") or []
        if not prompt or not msgs:
            continue
        response = (msgs[-1].get("content") or "").strip()
        if not response:
            continue
        rows.append({"messages": _msg(SYSTEM_MESSAGE_INSTRUCTION_FOLLOWING, prompt, response),
                     "source": "instruction"})
        if limit and len(rows) >= limit:
            break
    log.info("tuluif SFT: %d examples", len(rows))
    return rows


def load_numina_cot_rows(limit=None):
    """NuminaMath-CoT (\\boxed{}-native competition math) -> the math SFT set.

    Keeps only solutions that (a) contain \\boxed{} and (b) render short enough to fit
    max_seq_len 1024 intact, so training never sees an answer-less truncated solution.
    Randomly downsamples to NUMINA_CAP for a run size comparable to the IF study.
    Prompt format matches the DeepScaleR RL rollout (user-only turn + MATH_INSTRUCTION,
    no system message) so the SFT-taught format is exactly what GRPO rolls out.
    """
    ds = load_dataset(DS_NUMINA_COT, split="train")
    rows = []
    for ex in ds:
        prob = (ex.get("problem") or "").strip()
        sol = (ex.get("solution") or "").strip()
        if not prob or not sol or "\\boxed" not in sol:
            continue
        user = f"{prob}\n\n{MATH_INSTRUCTION}"
        if len(user) + len(sol) > NUMINA_MAX_CHARS:
            continue
        rows.append({"messages": _msg_no_system(user, sol), "source": "math"})
        if limit and len(rows) >= limit:
            break
    if limit is None and len(rows) > NUMINA_CAP:
        random.Random(0).shuffle(rows)  # deterministic downsample
        rows = rows[:NUMINA_CAP]
    log.info("numina-cot SFT: %d examples (boxed, <=%d chars%s)", len(rows),
             NUMINA_MAX_CHARS, "" if limit else f", cap {NUMINA_CAP}")
    return rows


def load_openr1_math_rows(limit=None):
    """Elliott/Openr1-Math-46k-8192 (long-CoT R1 traces) -> the Study E math SFT set.

    Schema is verl-style, not `messages`: `prompt` is a 2-turn chat list
    [system(OPENR1_SYSTEM), user(problem)] and `target` is a 1-turn list
    [assistant("<think>...</think>\\n\\n... \\boxed{...}")]. We concatenate them into
    the 3-turn `messages` this pipeline expects, keeping the system turn verbatim so
    the SFT format matches the DAPO GRPO rollout and the lm-eval prompt exactly.

    Only the \\boxed{} requirement is enforced here. Length is NOT filtered by
    characters (as load_numina_cot_rows does): the rows are already capped at 8192
    DeepSeek tokens, and the residual Qwen3-tokenizer drift is handled precisely by
    `data.drop_overlong` in tokenize.py, which measures real rendered tokens.
    """
    ds = load_dataset(DS_OPENR1_MATH, split="train")
    rows, n_skipped = [], 0
    for ex in ds:
        prompt = ex.get("prompt") or []
        target = ex.get("target") or []
        if not prompt or not target:
            n_skipped += 1
            continue
        msgs = [{"role": m["role"], "content": m["content"]} for m in prompt]
        msgs += [{"role": m["role"], "content": m["content"]} for m in target]
        if msgs[-1]["role"] != "assistant" or "\\boxed" not in msgs[-1]["content"]:
            n_skipped += 1
            continue
        rows.append({"messages": msgs, "source": "math"})
        if limit and len(rows) >= limit:
            break
    log.info("openr1-math SFT: %d examples (boxed; %d skipped)", len(rows), n_skipped)
    return rows


def build(cfg, limit=None) -> None:
    _force_anonymous_hf()
    rng = random.Random(cfg.data.split_seed)
    val_n = cfg.data.val_per_source

    loaders = {
        "math": load_gsm8k_rows,               # legacy GSM8K (#### N) — Study B
        "numina_math": load_numina_cot_rows,   # \boxed{} competition math — DeepScaleR-compatible
        "openr1_math": load_openr1_math_rows,  # long-CoT R1 traces — Study E, DAPO-compatible
        "instruction": load_tuluif_rows,
    }
    wanted = getattr(cfg.data, "sft_sources", None) or list(loaders)
    unknown = [s for s in wanted if s not in loaders]
    if unknown:
        raise ValueError(f"unknown sft_sources {unknown}; available: {sorted(loaders)}")
    log.info("building SFT sources: %s", wanted)
    sources = {s: loaders[s](limit) for s in wanted}

    train_parts, val_parts, stats = [], [], {}
    for src, rows in sources.items():
        rng.shuffle(rows)
        va, tr = rows[:val_n], rows[val_n:]
        val_parts.extend(va)
        train_parts.extend(tr)
        stats[src] = {"train": len(tr), "val": len(va)}
        log.info("  %s -> train=%d val=%d", src, len(tr), len(va))

    rng.shuffle(train_parts)
    train = Dataset.from_list(train_parts)
    val = Dataset.from_list(val_parts)

    os.makedirs(cfg.data.splits_dir, exist_ok=True)
    train.save_to_disk(os.path.join(cfg.data.splits_dir, "train"))
    val.save_to_disk(os.path.join(cfg.data.splits_dir, "val"))
    log.info("WROTE %s : train=%d val=%d  (%s)",
             cfg.data.splits_dir, len(train), len(val), stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="cap examples per source (smoke/testing)")
    args = ap.parse_args()
    build(load_config(args.config), limit=args.limit)


if __name__ == "__main__":
    main()
