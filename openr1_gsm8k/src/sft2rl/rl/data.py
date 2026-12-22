"""Prepare the mixed GRPO training/validation set from 4 RL datasets.

    python -m sft2rl.rl.data --config configs/rl/seed1.yaml [--smoke]

Each source is normalized into ONE unified schema so the datasets concatenate and
every non-`prompt` column flows to the reward functions as aligned kwargs (trl
forwards all extra columns). A single mixed held-out val set carries `source` so we
get per-benchmark eval metrics from one evaluate() call.

Unified columns:
  - prompt               : conversational [{"role":"user","content": ...}]
  - source               : code | math_dapo | math_dapo_proc | math_deepscaler | ifeval
  - answer               : gold final answer (math); "" otherwise
  - tests                : JSON list[{"input","output"}] (code); "" otherwise
  - ifeval_instructions  : JSON list[str] (ifeval); "" otherwise
  - ifeval_kwargs        : JSON list[dict] (ifeval); "" otherwise
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random

from datasets import Dataset, concatenate_datasets, load_dataset

from .config import RLConfig, load_rl_config
from ..text_norm import norm_problem
from ..paper_prompts import (
    GSM8K_USER,
    MATH_INSTRUCTION,
    OPENR1_SYSTEM,
    SYSTEM_MESSAGE_GSM8K,
    SYSTEM_MESSAGE_INSTRUCTION_FOLLOWING,
)


def _force_anonymous_hf() -> None:
    """The box's cached HF token is malformed and 401s even public datasets."""
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    open("/tmp/empty_hf_token", "w").close()
    os.environ["HF_TOKEN_PATH"] = "/tmp/empty_hf_token"

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("sft2rl.rl.data")

# HF dataset identifiers.
DS_DEEPSCALER = "agentica-org/DeepScaleR-Preview-Dataset"
DS_DAPO = "BytedTsinghua-SIA/DAPO-Math-17k"
# Study E RL target: open-r1's deduped/cleaned DAPO (17,398 rows, vs the 1.79M-row
# raw set above). We take the `en` config -- the SFT corpus is English R1 traces, so
# the 3,282 `cn` prompts would shift the rollout distribution for reasons unrelated
# to the study. Flip DAPO_PROC_CONFIG to "all" to include them.
DS_DAPO_PROC = "open-r1/DAPO-Math-17k-Processed"
DAPO_PROC_CONFIG = "en"
# Rows to drop because they collide with a held-out benchmark. Produced by
# scripts/check_contamination.py; absent file -> no decontamination (and a warning,
# because for Study E "no blocklist" means the gate was never run).
DAPO_PROC_BLOCKLIST = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
    "configs", "rl", "openr1", "decontam_blocklist.json")
DS_IFEVAL = "google/IFEval"
DS_DEEPCODER = "agentica-org/DeepCoder-Preview-Dataset"
# balance-budget paper's math preference set -> we use its UNIQUE PROMPTS + the
# `reference_solution` gold for a verifiable GSM8K reward (GRPO, not DPO).
DS_GSM8K_PREF = "mohit-raghavendra/gsm8k-gpt4opreferences"
# Tulu-3 RLVR instruction-following: 14,973 prompts, ONE verifiable constraint each
# (binary reward). Verified disjoint from google/IFEval, which stays held-out for eval.
DS_RLVR_IFEVAL = "allenai/RLVR-IFeval"

CODE_INSTRUCTION = (
    "Read the problem and write a complete, self-contained Python program that reads "
    "from standard input and writes the answer to standard output. Put the final "
    "program inside a single ```python code block."
)

# Empty-string sentinels (Arrow needs a consistent, non-null dtype across rows).
EMPTY = ""


def _row(prompt_text, source, answer=EMPTY, tests=EMPTY,
         ifeval_instructions=EMPTY, ifeval_kwargs=EMPTY, ifeval_rlvr_gt=EMPTY,
         prompt_messages=None):
    return {
        "prompt": prompt_messages or [{"role": "user", "content": prompt_text}],
        "source": source,
        "answer": answer,
        "tests": tests,
        "ifeval_instructions": ifeval_instructions,
        "ifeval_kwargs": ifeval_kwargs,
        "ifeval_rlvr_gt": ifeval_rlvr_gt,
    }


# --------------------------------------------------------------------------- #
# Per-source loaders -> list[unified row]
# --------------------------------------------------------------------------- #
def load_deepscaler() -> list[dict]:
    ds = load_dataset(DS_DEEPSCALER, split="train")
    rows = []
    for ex in ds:
        ans = (ex.get("answer") or "").strip()
        prob = (ex.get("problem") or "").strip()
        if not ans or not prob:
            continue
        rows.append(_row(f"{prob}\n\n{MATH_INSTRUCTION}", "math_deepscaler", answer=ans))
    log.info("deepscaler: %d rows", len(rows))
    return rows


def load_dapo() -> list[dict]:
    ds = load_dataset(DS_DAPO, split="train")
    rows = []
    for ex in ds:
        gt = ex.get("reward_model", {}) or {}
        ans = str(gt.get("ground_truth", "")).strip()
        prompt = ex.get("prompt")
        # DAPO ships `prompt` already as a chat list with the answer-format
        # instruction baked into the content; keep it verbatim.
        if not ans or not prompt:
            continue
        if isinstance(prompt, list):
            msgs = [{"role": m.get("role", "user"), "content": m["content"]} for m in prompt]
            rows.append(_row(None, "math_dapo", answer=ans, prompt_messages=msgs))
        else:
            rows.append(_row(str(prompt), "math_dapo", answer=ans))
    log.info("dapo: %d rows", len(rows))
    return rows


def load_dapo_processed() -> list[dict]:
    """open-r1/DAPO-Math-17k-Processed -> the Study E GRPO target.

    Unlike `load_dapo` (raw DAPO, whose `prompt` is a chat list we keep verbatim),
    this set's `prompt` is a bare problem STRING and its `source_prompt` asks for an
    `Answer: $Answer` trailer. We DISCARD `source_prompt` and re-render with
    OPENR1_SYSTEM instead, so the rollout format is byte-identical to what the
    OpenR1 SFT taught (<think>...</think> then \\boxed{}) -- Study D's lesson that
    SFT format must match the RL rollout. The \\boxed{} answer is what
    rewards/math_reward.py scores.

    DECONTAMINATION: measured overlap with the held-out benchmarks is AMC-2023 30%
    (12/40) and MATH-500 2.4% (12/500), so rows named in DAPO_PROC_BLOCKLIST are
    dropped here. Removing them from TRAINING (rather than shrinking the benchmarks)
    keeps all five eval sets intact at full size, at a cost of ~0.2% of RL prompts.
    """
    blocked, blocklist_path = set(), os.path.abspath(DAPO_PROC_BLOCKLIST)
    if os.path.exists(blocklist_path):
        with open(blocklist_path) as f:
            blocked = set(json.load(f)["blocked"])
        log.info("decontamination blocklist: %d entries from %s",
                 len(blocked), blocklist_path)
    else:
        log.warning("NO decontamination blocklist at %s -- benchmarks may leak into "
                    "RL training. Run scripts/check_contamination.py first.",
                    blocklist_path)

    ds = load_dataset(DS_DAPO_PROC, DAPO_PROC_CONFIG, split="train")
    rows, seen = [], set()
    n_dup = n_skipped = n_blocked = 0
    for ex in ds:
        prob = (ex.get("prompt") or "").strip()
        gt = ex.get("reward_model") or {}
        ans = str(gt.get("ground_truth", "") or ex.get("solution", "") or "").strip()
        if not prob or not ans:
            n_skipped += 1
            continue
        if prob in seen:
            n_dup += 1
            continue
        seen.add(prob)
        if blocked and norm_problem(prob) in blocked:
            n_blocked += 1
            continue
        rows.append(_row(None, "math_dapo_proc", answer=ans, prompt_messages=[
            {"role": "system", "content": OPENR1_SYSTEM},
            {"role": "user", "content": prob},
        ]))
    log.info("dapo-processed (%s): %d rows (%d dup, %d skipped, %d decontaminated)",
             DAPO_PROC_CONFIG, len(rows), n_dup, n_skipped, n_blocked)
    return rows


def load_ifeval() -> list[dict]:
    ds = load_dataset(DS_IFEVAL, split="train")
    rows = []
    for ex in ds:
        prob = (ex.get("prompt") or "").strip()
        instrs = ex.get("instruction_id_list") or []
        kwargs = ex.get("kwargs") or []
        if not prob or not instrs:
            continue
        # Prepend the paper's instruction-following system message so the RL prompt
        # format matches the SFT format (SFT trained IF with this system message).
        msgs = [
            {"role": "system", "content": SYSTEM_MESSAGE_INSTRUCTION_FOLLOWING},
            {"role": "user", "content": prob},
        ]
        rows.append(_row(
            None, "ifeval", prompt_messages=msgs,
            ifeval_instructions=json.dumps(instrs),
            ifeval_kwargs=json.dumps(kwargs, default=str),
        ))
    log.info("ifeval: %d rows", len(rows))
    return rows


def load_ifeval_rlvr() -> list[dict]:
    """Tulu-3 RLVR-IFeval: one verifiable constraint per prompt -> binary reward.

    The dataset's `ground_truth` blob (func_name + kwargs) rides along verbatim as
    `ifeval_rlvr_gt`; `rewards/ifeval_rlvr.py` dispatches on it. Prompts get the same
    instruction-following system message the SFT data uses, so the RL prompt format
    matches what the policy was trained on.
    """
    ds = load_dataset(DS_RLVR_IFEVAL, split="train")
    rows = []
    for ex in ds:
        msgs_in = ex.get("messages") or []
        gt = ex.get("ground_truth")
        if not msgs_in or not gt:
            continue
        user = (msgs_in[0].get("content") or "").strip()
        if not user:
            continue
        msgs = [
            {"role": "system", "content": SYSTEM_MESSAGE_INSTRUCTION_FOLLOWING},
            {"role": "user", "content": user},
        ]
        rows.append(_row(None, "ifeval_rlvr", prompt_messages=msgs,
                         ifeval_rlvr_gt=gt if isinstance(gt, str) else json.dumps(gt)))
    log.info("ifeval_rlvr: %d rows", len(rows))
    return rows


def load_gsm8k_pref() -> list[dict]:
    """UNIQUE gsm8k prompts from the paper's preference set + gold reference_solution.

    Prompt is rendered in the paper's format: system (step-format instruction) +
    user "Question: {q}\\nAnswer:". Gold = `reference_solution` (clean integer string)
    -> verifiable GSM8K reward. Deduped on the raw question (16,599 pairs -> ~5,797).
    """
    ds = load_dataset(DS_GSM8K_PREF, split="train")
    rows, seen = [], set()
    for ex in ds:
        prob = (ex.get("prompt") or "").strip()
        ans = str(ex.get("reference_solution") or "").strip()
        if not prob or not ans or prob in seen:
            continue
        seen.add(prob)
        msgs = [
            {"role": "system", "content": SYSTEM_MESSAGE_GSM8K},
            {"role": "user", "content": GSM8K_USER.format(question=prob)},
        ]
        rows.append(_row(None, "math_gsm8k", answer=ans, prompt_messages=msgs))
    log.info("gsm8k_pref: %d unique prompts", len(rows))
    return rows


def _normalize_code_tests(raw_tests, fmt_hint=None):
    """Return list[{"input","output"}] for stdin/stdout tests, or [] if not parseable."""
    if not raw_tests:
        return []
    obj = raw_tests
    if isinstance(raw_tests, str):
        try:
            obj = json.loads(raw_tests)
        except Exception:
            return []
    out = []
    if isinstance(obj, dict) and "inputs" in obj and "outputs" in obj:
        # taco format: {"inputs": [...], "outputs": [...]}
        for i, o in zip(obj["inputs"], obj["outputs"]):
            out.append({"input": _as_text(i), "output": _as_text(o)})
    elif isinstance(obj, list):
        # lcbv5: {input, output, testtype}; primeintellect: {type, input, output}
        for t in obj:
            if not isinstance(t, dict) or "input" not in t or "output" not in t:
                return []  # functional / unknown -> skip whole problem
            ttype = (t.get("testtype") or t.get("type") or "stdin").lower()
            if "stdin" not in ttype and "stdout" not in ttype:
                return []  # functional/call-based -> skip (code_stdin_only)
            out.append({"input": _as_text(t["input"]), "output": _as_text(t["output"])})
    return out


def _as_text(x):
    if isinstance(x, list):
        return "".join(str(i) for i in x)
    return str(x)


def load_deepcoder(cfg: RLConfig) -> list[dict]:
    rows, dropped_func, dropped_notests = [], 0, 0
    for conf in cfg.data.deepcoder_configs:
        try:
            ds = load_dataset(DS_DEEPCODER, conf, split="train")
        except Exception as e:  # noqa: BLE001
            log.warning("deepcoder config %s skipped: %s", conf, e)
            continue
        for ex in ds:
            prob = (ex.get("problem") or "").strip()
            starter = (ex.get("starter_code") or "").strip()
            func_name = (ex.get("metadata") or {}).get("func_name")
            if cfg.data.code_stdin_only and (starter or func_name):
                dropped_func += 1
                continue
            tests = _normalize_code_tests(ex.get("tests"))
            if not tests:
                dropped_notests += 1
                continue
            # cap tests per problem to bound sandbox time
            tests = tests[:20]
            rows.append(_row(f"{prob}\n\n{CODE_INSTRUCTION}", "code",
                             tests=json.dumps(tests)))
    log.info("deepcoder: %d rows (dropped %d functional, %d unparseable-tests)",
             len(rows), dropped_func, dropped_notests)
    return rows


# --------------------------------------------------------------------------- #
# Mixture assembly
# --------------------------------------------------------------------------- #
def _cap_and_split(rows, val_n, max_train, rng):
    rng.shuffle(rows)
    val = rows[:val_n]
    train = rows[val_n:]
    if max_train is not None:
        train = train[:max_train]
    return train, val


def build(cfg: RLConfig, smoke: bool = False) -> None:
    _force_anonymous_hf()
    rng = random.Random(cfg.data.split_seed)
    loaders = {
        "math_deepscaler": load_deepscaler,
        "math_dapo": load_dapo,
        "math_dapo_proc": load_dapo_processed,
        "math_gsm8k": load_gsm8k_pref,
        "ifeval": load_ifeval,
        "ifeval_rlvr": load_ifeval_rlvr,
        "code": lambda: load_deepcoder(cfg),
    }
    val_n = 8 if smoke else cfg.data.val_per_source
    max_train = 64 if smoke else cfg.data.max_train_per_source

    upsample = cfg.data.upsample_per_source or {}
    train_parts, val_parts, stats = [], [], {}
    for src in cfg.data.sources:
        rows = loaders[src]()
        tr, va = _cap_and_split(rows, val_n, max_train, rng)
        n_unique = len(tr)
        target = upsample.get(src)
        if target and 0 < n_unique < target:
            # Tile (repeat, cycling) the unique train rows up to `target`.
            reps = (target + n_unique - 1) // n_unique
            tr = (tr * reps)[:target]
            rng.shuffle(tr)
            log.info("  %s: upsampled train %d unique -> %d rows", src, n_unique, len(tr))
        train_parts.append(Dataset.from_list(tr))
        val_parts.append(Dataset.from_list(va))
        stats[src] = {"train": len(tr), "train_unique": n_unique, "val": len(va)}
        log.info("  %s -> train=%d (unique %d) val=%d", src, len(tr), n_unique, len(va))

    train = concatenate_datasets(train_parts).shuffle(seed=cfg.data.split_seed)
    val = concatenate_datasets(val_parts)

    out = cfg.data.rl_data_dir + ("_smoke" if smoke else "")
    os.makedirs(out, exist_ok=True)
    train.save_to_disk(os.path.join(out, "train"))
    val.save_to_disk(os.path.join(out, "val"))
    # Aggregate weights = val size per source (uniform-ish); used for the
    # token/size-weighted overall eval reward.
    weights = {s: stats[s]["val"] for s in stats}
    with open(os.path.join(out, "rl_stats.json"), "w") as f:
        json.dump({"per_source": stats, "weights": weights,
                   "total_train": len(train), "total_val": len(val)}, f, indent=2)
    log.info("WROTE %s : train=%d val=%d", out, len(train), len(val))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny mixture for pipeline testing")
    args = ap.parse_args()
    build(load_rl_config(args.config), smoke=args.smoke)


if __name__ == "__main__":
    main()
