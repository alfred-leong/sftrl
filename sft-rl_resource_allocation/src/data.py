"""Data loading, decontamination, splits, chat formatting and token statistics.

    python -m src.data splits   # decontaminate, split, write data/splits/ + reports/decontamination.json
    python -m src.data stats    # reports/dataset_stats.json (needs splits)

Split procedure (deterministic given configs/data.yaml:seed):
  1. Drop training rows whose problem matches a benchmark problem (exact after normalisation, or
     >= overlap_threshold of the benchmark problem's word n-grams appear in the row's problem).
  2. Shuffle the remaining rows with numpy default_rng(seed).
  3. The first val_size rows are the validation set; the rest, in that shuffled order, are the
     training pool. The pool order IS the trace-purchase order: an SFT run with n traces uses
     pool rows [0, n), so runs with smaller n are nested subsets of runs with larger n.
"""
from __future__ import annotations

import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Experiment namespace. EXP unset = the original Qwen3-1.7B-Base study: configs/*.yaml only, outputs under
# runs/qwen3-1.7b/, eval_results/qwen3-1.7b/, reports/qwen3-1.7b/, logs/qwen3-1.7b/. EXP=<name> (e.g.
# qwen3-4b) overlays configs/exp/<name>/<file> on top of configs/<file> and puts every output under
# runs/<name>/, eval_results/<name>/, reports/<name>/, logs/<name>/. checkpoints/<name>/ follows from
# runs/<name>/ (src/rl_train.py). Data splits and dataset statistics are shared by all experiments.
EXP = os.environ.get("EXP", "").strip()


# output namespace of the original study (EXP unset); reports/ root holds the cross-model index and
# dataset-level files (decontamination, dataset stats)
DEFAULT_EXP = "qwen3-1.7b"


def xdir(kind: str) -> Path:
    """Experiment output dir for kind in {runs, eval_results, reports, logs}."""
    return ROOT / kind / (EXP or DEFAULT_EXP)


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_yaml(name: str) -> dict:
    with open(ROOT / "configs" / name) as f:
        cfg = yaml.safe_load(f)
    over = ROOT / "configs" / "exp" / EXP / name
    if EXP and over.exists():
        with open(over) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return cfg


def data_cfg() -> dict:
    return load_yaml("data.yaml")


@lru_cache(maxsize=None)
def tokenizer(path: str | None = None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(ROOT / (path or data_cfg()["model_path"])))


# ----------------------------------------------------------------------------- chat formatting

def as_messages(prompt) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in prompt]


SYSTEM_PROMPT: str | None = None


def system_prompt() -> str:
    """The dataset's (single, shared) system prompt; reused verbatim for benchmark problems."""
    global SYSTEM_PROMPT
    if SYSTEM_PROMPT is None:
        df = pd.read_parquet(ROOT / data_cfg()["dataset_path"], columns=["prompt"])
        sys_prompts = df.prompt.map(lambda p: p[0]["content"]).unique()
        assert len(sys_prompts) == 1, "expected one shared system prompt"
        SYSTEM_PROMPT = sys_prompts[0]
    return SYSTEM_PROMPT


def problem_messages(problem: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt()}, {"role": "user", "content": problem}]


def prompt_text(tok, messages: list[dict]) -> str:
    """The model's chat template with the generation prompt (Qwen3: '<|im_start|>assistant\\n';
    Llama 3: '<|start_header_id|>assistant<|end_header_id|>\\n\\n', template added by src/prepare_llama.py).
    The text includes any BOS the template emits; tokenize it with add_special_tokens=False.

    SFT and RL training and all evaluation build the model input with this one function.
    """
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def response_end() -> str:
    """End-of-turn token appended to every SFT response (data.yaml response_end; Qwen3: <|im_end|>)."""
    return data_cfg().get("response_end", "<|im_end|>")


def sft_tok_dir() -> Path:
    """Where the per-tokenizer SFT token cache lives (data.yaml sft_tok_dir; default: splits_dir,
    which holds the Qwen3-tokenizer cache shared by all Qwen3 sizes)."""
    cfg = data_cfg()
    return ROOT / cfg.get("sft_tok_dir", cfg["splits_dir"])


def sft_tokens(tok, prompt_msgs: list[dict], target: str, max_len: int):
    """input_ids and loss mask (1 on assistant tokens) for one SFT example.

    The response is the raw `target` text followed by <|im_end|>, appended to the generation
    prompt, so the trained continuation is exactly what the model is asked to produce at
    inference. Returns None if the example is longer than max_len (never truncated).
    """
    p = tok(prompt_text(tok, prompt_msgs), add_special_tokens=False)["input_ids"]
    r = tok(target + response_end(), add_special_tokens=False)["input_ids"]
    if len(p) + len(r) > max_len:
        return None
    return p + r, [0] * len(p) + [1] * len(r)


def user_problem(prompt) -> str:
    return next(m["content"] for m in prompt if m["role"] == "user")


# ----------------------------------------------------------------------------- benchmarks

def load_benchmark(name: str) -> pd.DataFrame:
    b = data_cfg()["benchmarks"][name]
    f = ROOT / b["file"]
    df = pd.read_json(f, lines=True) if f.suffix == ".jsonl" else pd.read_parquet(f)
    out = pd.DataFrame({"problem": df[b["problem"]].astype(str), "answer": df[b["answer"]].map(_answer_str)})
    out["benchmark"] = name
    out["idx"] = range(len(out))
    return out


def _answer_str(a) -> str:
    if isinstance(a, float) and a.is_integer():
        return str(int(a))
    return str(a)


# ----------------------------------------------------------------------------- decontamination

def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\\[a-z]+", " ", s)          # drop latex command names
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def _ngrams(words: list[str], n: int) -> set:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def find_contamination(train_problems: pd.Series, cfg: dict) -> list[dict]:
    n, thr = cfg["decontam"]["ngram"], cfg["decontam"]["overlap_threshold"]
    bench = pd.concat([load_benchmark(b) for b in cfg["benchmarks"]], ignore_index=True)
    exact = {}
    index: dict[tuple, list[int]] = {}
    grams = []
    for j, p in enumerate(bench.problem):
        np_ = _norm(p)
        exact.setdefault(np_, []).append(j)
        g = _ngrams(np_.split(), n)
        grams.append(g)
        for t in g:
            index.setdefault(t, []).append(j)
    hits = []
    for i, p in enumerate(train_problems):
        np_ = _norm(p)
        matched = {j: ("exact", 1.0) for j in exact.get(np_, [])}
        counts: dict[int, int] = {}
        for t in _ngrams(np_.split(), n):
            for j in index.get(t, ()):
                counts[j] = counts.get(j, 0) + 1
        for j, c in counts.items():
            frac = c / max(len(grams[j]), 1)
            if frac >= thr and j not in matched:
                matched[j] = ("near", round(frac, 3))
        for j, (kind, frac) in matched.items():
            hits.append({"train_row": int(i), "benchmark": bench.benchmark[j], "bench_idx": int(bench.idx[j]),
                         "kind": kind, "overlap": frac,
                         "train_problem": p[:300], "bench_problem": bench.problem[j][:300]})
    return hits


# ----------------------------------------------------------------------------- splits

def make_splits():
    cfg = data_cfg()
    raw = pd.read_parquet(ROOT / cfg["dataset_path"])
    raw["orig_idx"] = np.arange(len(raw))
    problems = raw.prompt.map(user_problem)

    hits = find_contamination(problems, cfg)
    bad = sorted({h["train_row"] for h in hits})
    by_bench = {}
    for h in hits:
        by_bench.setdefault(h["benchmark"], {"exact": set(), "near": set()})[h["kind"]].add(h["bench_idx"])
    report = {
        "method": f"normalised exact match or >= {cfg['decontam']['overlap_threshold']} of the benchmark "
                  f"problem's word {cfg['decontam']['ngram']}-grams present in the training problem",
        "n_train_rows_removed": len(bad),
        "benchmark_problems_hit": {b: {k: len(v) for k, v in d.items()} for b, d in by_bench.items()},
        "hits": hits,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/decontamination.json").write_text(json.dumps(report, indent=1))

    keep = raw.drop(index=bad).reset_index(drop=True)
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(keep))
    keep = keep.iloc[order].reset_index(drop=True)
    val, pool = keep.iloc[:cfg["val_size"]].copy(), keep.iloc[cfg["val_size"]:].copy()

    tok = tokenizer()
    for df in (val, pool):
        df["ground_truth"] = df.reward_model.map(lambda r: r["ground_truth"])
        df["target_text"] = df.target.map(lambda t: t[0]["content"])
        df["prompt_tokens"] = [len(x) for x in tok([prompt_text(tok, as_messages(p)) for p in df.prompt],
                                                   add_special_tokens=False)["input_ids"]]
        df["target_tokens"] = [len(x) for x in tok(df.target_text.tolist(), add_special_tokens=False)["input_ids"]]
        # +1 for the <|im_end|> appended to every SFT response
        df["sft_tokens"] = df.prompt_tokens + df.target_tokens + 1
    pool["order"] = np.arange(len(pool))

    out = ROOT / cfg["splits_dir"]
    out.mkdir(parents=True, exist_ok=True)
    val.to_parquet(out / "val.parquet")
    pool.to_parquet(out / "pool.parquet")
    (out / "indices.json").write_text(json.dumps({
        "seed": cfg["seed"], "dataset": cfg["dataset_path"],
        "removed_contaminated_orig_idx": raw.orig_idx.iloc[bad].tolist(),
        "val_orig_idx": val.orig_idx.tolist(),
        "pool_orig_idx_in_purchase_order": pool.orig_idx.tolist(),
    }))
    print(f"removed {len(bad)} contaminated rows; val {len(val)}, pool {len(pool)}")
    print(json.dumps(report["benchmark_problems_hit"]))


def load_split(name: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / data_cfg()["splits_dir"] / f"{name}.parquet")


# ----------------------------------------------------------------------------- stats

def trace_cost_usd(trace_tokens: float, c_gen: float, kept_fraction: float) -> float:
    return c_gen / 1e6 * trace_tokens / kept_fraction


def dataset_stats():
    cost = load_yaml("cost.yaml")["cost"]
    pool, val = load_split("pool"), load_split("val")
    cfg = data_cfg()

    def dist(x):
        x = np.asarray(x)
        return {"mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
                "p99": float(np.percentile(x, 99)), "max": int(x.max()), "min": int(x.min()), "sum": int(x.sum())}

    tot = int(pool.target_tokens.sum())
    scen = {}
    for name, c_gen in cost["trace_price_scenarios"].items():
        for kf in cost["kept_fraction_scenarios"]:
            full = trace_cost_usd(tot, c_gen, kf)
            cum = trace_cost_usd(pool.target_tokens.cumsum().to_numpy(), c_gen, kf)
            n_trace_only = int(np.searchsorted(cum, cost["budget_usd"], side="right"))
            scen[f"{name}@kept{kf}"] = {
                "c_gen_usd_per_M": c_gen, "kept_fraction": kf, "effective_price_usd_per_M": c_gen / kf,
                "full_pool_trace_cost_usd": round(full, 2),
                "full_pool_affordable_on_traces_alone": bool(full <= cost["budget_usd"]),
                "max_n_if_budget_spent_only_on_traces": n_trace_only,
            }
    stats = {
        "dataset": cfg["dataset_path"], "tokenizer": cfg["model_path"],
        "trace_token_definition": "Qwen3 tokenizer tokens of the `target` field (assistant message "
                                  "content incl. <think>...</think> and solution); proxy for teacher "
                                  "(DeepSeek-R1) output tokens. Prompt tokens are not charged.",
        "n_pool": len(pool), "n_val": len(val),
        "target_tokens": dist(pool.target_tokens),
        "prompt_tokens": dist(pool.prompt_tokens),
        "sft_sequence_tokens": dist(pool.sft_tokens),
        "n_target_over_max_response_len": int((pool.target_tokens + 1 > cfg["max_response_len"]).sum()),
        "n_prompt_over_max_prompt_len": int((pool.prompt_tokens > cfg["max_prompt_len"]).sum()),
        "val_target_tokens": dist(val.target_tokens),
        "full_pool_trace_tokens": tot,
        "trace_cost_scenarios": scen,
        "budget_usd": cost["budget_usd"],
    }
    (ROOT / "reports/dataset_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "trace_cost_scenarios"}, indent=1))
    for k, v in scen.items():
        print(f"{k:32s} full-pool ${v['full_pool_trace_cost_usd']:>9,.2f}  traces-only max n {v['max_n_if_budget_spent_only_on_traces']}")


# ----------------------------------------------------------------------------- SFT token cache

def tokenize_for_sft():
    """<sft_tok_dir>/{pool,val}_sft_tok.parquet: input_ids (prompt + target + end-of-turn) and prompt_len.

    CPU preprocessing done once (not charged as GPU time). Same tokens as sft_tokens().
    target_tokens is always the split's Qwen3-tokenizer count: it prices the purchased traces (a
    property of the teacher's output), so trace costs are identical for every student model.
    For a non-Qwen tokenizer (sft_tok_dir set), rows longer than max_response_len student tokens
    are reported, not dropped: the caller must decide (none expected; see reports/<EXP>/sft_token_stats.json).
    """
    cfg = data_cfg()
    tok = tokenizer()
    out = sft_tok_dir()
    out.mkdir(parents=True, exist_ok=True)
    shared = "sft_tok_dir" not in cfg
    stats = {"tokenizer": cfg["model_path"], "response_end": response_end()}
    for name in ("val", "pool"):
        df = load_split(name)
        p = tok([prompt_text(tok, as_messages(x)) for x in df.prompt], add_special_tokens=False)["input_ids"]
        r = tok([t + response_end() for t in df.target_text], add_special_tokens=False)["input_ids"]
        if shared:
            assert all(len(a) + len(b) == n for a, b, n in zip(p, r, df.sft_tokens)), "token count mismatch"
        pd.DataFrame({"input_ids": [a + b for a, b in zip(p, r)], "prompt_len": [len(a) for a in p],
                      "target_tokens": df.target_tokens.to_numpy()}).to_parquet(out / f"{name}_sft_tok.parquet")
        rl = np.array([len(b) for b in r]); pl = np.array([len(a) for a in p])
        stats[name] = {"n": len(df), "response_tokens_incl_end": {"mean": float(rl.mean()), "max": int(rl.max()), "sum": int(rl.sum())},
                       "prompt_tokens": {"mean": float(pl.mean()), "max": int(pl.max())},
                       "sft_tokens_sum": int(rl.sum() + pl.sum()),
                       "teacher_qwen3_target_tokens_sum": int(df.target_tokens.sum()),
                       "n_response_over_max_response_len": int((rl > cfg["max_response_len"]).sum()),
                       "n_prompt_over_max_prompt_len": int((pl > cfg["max_prompt_len"]).sum())}
        print(name, json.dumps(stats[name]))
    if not shared:
        xdir("reports").mkdir(parents=True, exist_ok=True)
        (xdir("reports") / "sft_token_stats.json").write_text(json.dumps(stats, indent=1))


def load_sft_tokens(name: str, n: int | None = None):
    df = pd.read_parquet(sft_tok_dir() / f"{name}_sft_tok.parquet")
    if n is not None:
        df = df.iloc[:n]
    return [np.asarray(x, dtype=np.int64) for x in df.input_ids], df.prompt_len.to_numpy(), df.target_tokens.to_numpy()


def sft_lengths(name: str) -> np.ndarray:
    """Student-tokenizer SFT sequence lengths (prompt + response + end-of-turn), in split order."""
    df = pd.read_parquet(sft_tok_dir() / f"{name}_sft_tok.parquet", columns=["input_ids"])
    return df.input_ids.map(len).to_numpy()


if __name__ == "__main__":
    {"splits": make_splits, "stats": dataset_stats, "tokenize": tokenize_for_sft}[sys.argv[1]]()
