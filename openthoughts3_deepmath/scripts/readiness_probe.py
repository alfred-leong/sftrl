"""
GRPO-readiness probe for SFT checkpoints: sample a checkpoint on a small fixed set of GRPO training
prompts and a small fixed set of eval problems, then score per-set and combined metrics meant to
predict the checkpoint's GRPO gain (post-GRPO math average - SFT math average).

    python scripts/readiness_probe.py build
    python scripts/readiness_probe.py run <model dir> <set: grpo|eval> <out dir> [--rollouts 16]
    python scripts/readiness_probe.py analyze <probe root> [--labels labels.json]

build    writes data/probe/grpo32.parquet (32 rows of data/deepmath/grpo_deepmath_hard.parquet, the
         locked grpo_deepmath_dapo training set, seed 0) and data/probe/eval32.parquet (AIME24 10,
         AIME25 10, AMC23 8, MATH500 level-5 4, seed 0, in evalchemy's prompt format)
run      one vLLM engine (CUDA_VISIBLE_DEVICES) samples ROLLOUTS per prompt as grpo_deepmath_dapo.sh
         samples (chat template, temperature 0.7, top_p 1, no top_k, prompt + response <= 32768),
         keeping each rollout's sampled-token logprobs (raw, T=1) for the per-token NLL. Graded with
         deepmath_reward.compute_score (the GRPO reward: needs </think> and the last \\boxed{} after
         it); eval rollouts are also graded leniently (last \\boxed{} anywhere, as evalchemy does).
         Writes <out dir>/rollouts.parquet. (rescore <probe root> re-grades the lenient column.)
analyze  reads <probe root>/<ckpt>/{grpo,eval}/rollouts.parquet and writes <probe root>/metrics.csv
         (one row per checkpoint, 95% paired bootstrap intervals over prompts) and, with --labels
         (scripts/readiness_labels.py output, or JSON {ckpt dir name: grpo_gain}), correlations.csv: Spearman of each metric with the gain,
         and partial Spearman given SFT step (the baseline every metric has to beat).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
PROBE_DIR = ROOT / "data/probe"
EVAL_DIR = ROOT / "third_party/evalchemy/eval/chat_benchmarks"
EVAL_PROMPT = "Problem: {problem}\nMark your solution with \\boxed\nAnswer:"  # evalchemy AIME/AMC/MATH500
MAX_LEN = 32768
N_PROMPTS = 32
SEED = 0


def build():
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    g = pd.read_parquet(ROOT / "data/deepmath/grpo_deepmath_hard.parquet").sample(N_PROMPTS, random_state=SEED)
    g = pd.DataFrame(
        {
            "pid": [f"deepmath-{e['index']}" for e in g["extra_info"]],
            "source": "deepmath_hard",
            "messages": [[dict(m) for m in p] for p in g["prompt"]],
            "ground_truth": [m["ground_truth"] for m in g["reward_model"]],
            "difficulty": [float(e["difficulty"]) for e in g["extra_info"]],
        }
    )
    g.to_parquet(PROBE_DIR / "grpo32.parquet", index=False)

    rng = np.random.default_rng(SEED)
    jsonl = lambda f: [json.loads(x) for x in open(EVAL_DIR / f) if x.strip()]  # all four are JSON lines
    aime24, aime25 = jsonl("AIME24/data/aime24.json"), jsonl("AIME25/data/aime25.json")
    amc23, math500 = jsonl("AMC23/data/amc23.json"), jsonl("MATH500/data/math500.jsonl")
    math500 = [r for r in math500 if r["level"] == 5]
    rows = []
    for name, data, k, qkey in [("AIME24", aime24, 10, "problem"), ("AIME25", aime25, 10, "problem"), ("AMC23", amc23, 8, "question"), ("MATH500", math500, 4, "problem")]:
        for i in sorted(rng.choice(len(data), k, replace=False)):
            r = data[i]
            rows.append(
                {
                    "pid": f"{name}-{r.get('id', r.get('unique_id', i))}",
                    "source": name,
                    "messages": [{"role": "user", "content": EVAL_PROMPT.format(problem=r[qkey])}],
                    "ground_truth": str(r.get("answer", r.get("expected_answer"))),
                    "difficulty": float("nan"),
                }
            )
    pd.DataFrame(rows).to_parquet(PROBE_DIR / "eval32.parquet", index=False)
    print(f"wrote {PROBE_DIR}/grpo32.parquet ({len(g)}) and eval32.parquet ({len(rows)})")


def grade_lenient(text, ground_truth):
    """evalchemy-style: the last \\boxed{} of the answer after </think>, or of the whole text when the
    thinking never closed (no </think> required)."""
    from cookbook_math_grading import extract_boxed
    from cookbook_math_reward import safe_grade

    for part in [text.rsplit("</think>", 1)[-1], text]:
        try:
            return safe_grade(extract_boxed(part), ground_truth)
        except ValueError:
            continue
    return False


def rescore(args):
    """Re-grade the lenient column of saved rollouts (no re-sampling)."""
    for f in Path(args.root).glob("*/*/rollouts.parquet"):
        r = pd.read_parquet(f)
        gt = pd.read_parquet(PROBE_DIR / f"{f.parent.name}32.parquet").set_index("pid")["ground_truth"]
        r["correct_lenient"] = [grade_lenient(t, gt[p]) for t, p in zip(r["text"], r["pid"])]
        r.to_parquet(f, index=False)
        print(f, "strict", round(r["correct"].mean(), 3), "lenient", round(r["correct_lenient"].mean(), 3))


def run(args):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from deepmath_reward import compute_score

    df = pd.read_parquet(PROBE_DIR / f"{args.set}32.parquet")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(model=args.model, max_model_len=MAX_LEN, gpu_memory_utilization=0.9, seed=SEED, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    prompts, params = [], []
    for msgs in df["messages"]:
        ids = tok.apply_chat_template(list(msgs), add_generation_prompt=True, tokenize=True)
        ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(SamplingParams(n=args.rollouts, temperature=0.7, top_p=1.0, top_k=0, max_tokens=MAX_LEN - len(ids), skip_special_tokens=True, logprobs=0))
    outs = llm.generate(prompts, params)
    rows = []
    for (_, row), prompt, o in zip(df.iterrows(), prompts, outs):
        budget = MAX_LEN - len(prompt["prompt_token_ids"])
        for k, c in enumerate(o.outputs):
            n = len(c.token_ids)
            s = compute_score(c.text, row["ground_truth"], length=n, budget=budget)
            lp = np.array([d[t].logprob for d, t in zip(c.logprobs, c.token_ids)], dtype=np.float64) if c.logprobs else np.array([np.nan])
            lenient = grade_lenient(c.text, row["ground_truth"])
            rows.append(
                {
                    "pid": row["pid"],
                    "source": row["source"],
                    "rollout": k,
                    "correct": bool(s["acc"]),
                    "correct_lenient": bool(lenient),
                    "format": bool(s["format"]),
                    "closed_think": "</think>" in c.text,
                    "truncated": bool(s["truncated"]),
                    "reward": float(s["score"]),
                    "length": n,
                    "nll_mean": float(-lp.mean()),
                    "text": c.text,
                }
            )
    pd.DataFrame(rows).to_parquet(out / "rollouts.parquet", index=False)
    r = pd.DataFrame(rows)
    print(json.dumps({"model": args.model, "set": args.set, "pass@1": r["correct"].mean(), "truncated": r["truncated"].mean(), "mean_length": r["length"].mean()}, indent=1))


# ---------- metrics ----------


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def per_prompt(r, col="correct"):
    """One row per prompt: n, c (correct), c8 (correct in first 8), trunc share, nll on wrong/right rollouts."""
    g = r.groupby("pid")
    p = pd.DataFrame({"n": g.size(), "c": g[col].sum(), "c8": r[r["rollout"] < 8].groupby("pid")[col].sum(), "trunc": g["truncated"].mean(), "len": g["length"].mean()})
    p["nll_wrong"] = r[~r[col]].groupby("pid")["nll_mean"].mean()
    p["nll_right"] = r[r[col]].groupby("pid")["nll_mean"].mean()
    p["nll"] = g["nll_mean"].mean()
    return p


def set_metrics(p):
    q = p["c"] / p["n"]
    n8 = np.minimum(p["n"], 8)
    return {
        "pass1": q.mean(),
        "pass16": np.mean([pass_at_k(n, c, 16) for n, c in zip(p["n"], p["c"])]),
        "headroom": np.mean([pass_at_k(n, c, 16) for n, c in zip(p["n"], p["c"])]) - q.mean(),
        "learn8": ((p["c8"] > 0) & (p["c8"] < n8)).mean(),
        "learn16": ((p["c"] > 0) & (p["c"] < p["n"])).mean(),
        "signal": (q * (1 - q)).mean(),
        "all_wrong": (p["c"] == 0).mean(),
        "all_right": (p["c"] == p["n"]).mean(),
        "trunc": p["trunc"].mean(),
        "len": p["len"].mean(),
        "nll": p["nll"].mean(),
        "nll_wrong": p["nll_wrong"].mean(),
        "nll_right": p["nll_right"].mean(),
    }


def wasserstein1(a, b):
    a, b = np.sort(np.asarray(a)), np.sort(np.asarray(b))
    grid = np.linspace(0, 1, 101)
    return np.mean(np.abs(np.quantile(a, grid) - np.quantile(b, grid)))


def all_metrics(pg, pe):
    T, E = set_metrics(pg), set_metrics(pe)
    m = {f"T_{k}": v for k, v in T.items()} | {f"E_{k}": v for k, v in E.items()}
    m["C_signal_x_headroom"] = T["signal"] * E["headroom"]
    m["C_joint_learn"] = np.sqrt(T["learn8"] * E["learn16"])
    m["C_difficulty_gap"] = wasserstein1(pg["c"] / pg["n"], pe["c"] / pe["n"])
    m["C_trunc_adj_signal_x_headroom"] = T["signal"] * (1 - T["trunc"]) * E["headroom"]
    m["C_explore"] = E["nll_wrong"] * T["learn8"]
    return m


def step_of(ckpt):
    return 0 if ckpt == "base" else int(ckpt.removeprefix("sft"))


def rankdata(x):
    return pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()  # average ranks for ties, as scipy


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    return np.corrcoef(rx, ry)[0, 1] if rx.std() > 0 and ry.std() > 0 else np.nan


def partial_spearman(x, y, z):
    """Spearman of x and y with z (SFT step) partialled out of both ranks."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda v: v - np.polyval(np.polyfit(rz, v, 1), rz)
    ex, ey = res(rx), res(ry)
    return np.corrcoef(ex, ey)[0, 1] if ex.std() > 1e-9 and ey.std() > 1e-9 else np.nan


def analyze(args):
    """Paired bootstrap: each draw resamples the same prompts for every checkpoint (the sets are
    fixed), so intervals on between-checkpoint differences and on correlations with the GRPO gain
    reflect prompt-sampling noise only."""
    root = Path(args.root)
    ckpts = sorted((d.name for d in root.iterdir() if (d / "grpo/rollouts.parquet").exists() and (d / "eval/rollouts.parquet").exists()), key=step_of)
    load = lambda ck, s: per_prompt(pd.read_parquet(root / ck / s / "rollouts.parquet").drop(columns="text"))
    P = {ck: (load(ck, "grpo"), load(ck, "eval")) for ck in ckpts}
    tp, ep = P[ckpts[0]][0].index, P[ckpts[0]][1].index
    P = {ck: (g.loc[tp], e.loc[ep]) for ck, (g, e) in P.items()}  # same prompt order everywhere
    point = pd.DataFrame({ck: all_metrics(g, e) for ck, (g, e) in P.items()}).T
    point.insert(0, "sft_step", [step_of(c) for c in ckpts])
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(args.boot):
        it, ie = rng.integers(0, len(tp), len(tp)), rng.integers(0, len(ep), len(ep))
        boots.append(pd.DataFrame({ck: all_metrics(g.iloc[it], e.iloc[ie]) for ck, (g, e) in P.items()}).T)
    keys = [k for k in point.columns if k != "sft_step"]
    out = point.copy()
    for k in keys:
        out[f"{k}_lo"] = [np.quantile([b.loc[ck, k] for b in boots], 0.025) for ck in ckpts]
        out[f"{k}_hi"] = [np.quantile([b.loc[ck, k] for b in boots], 0.975) for ck in ckpts]
    out.to_csv(root / "metrics.csv", index_label="ckpt")
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.3f}".format):
        print(point.T)
    if not args.labels:
        return
    lab = json.load(open(args.labels))
    if all(isinstance(v, dict) for v in lab.values()):  # scripts/readiness_labels.py output
        lab = lab[args.label]
    have = [c for c in ckpts if c in lab]
    if len(have) < 3:
        print(f"only {len(have)} labelled checkpoints ({have}); need >= 3 for correlations")
        return
    gain = np.array([lab[c] for c in have])
    steps = point.loc[have, "sft_step"].to_numpy()
    rows = []
    for k in ["sft_step"] + keys:
        draws = [spearman(b.loc[have, k] if k != "sft_step" else steps, gain) for b in boots]
        pdraws = [partial_spearman(b.loc[have, k], gain, steps) for b in boots] if k != "sft_step" else [np.nan]
        rows.append(
            {
                "metric": k,
                "rho": spearman(point.loc[have, k], gain),
                "rho_lo": np.nanquantile(draws, 0.025),
                "rho_hi": np.nanquantile(draws, 0.975),
                "partial_rho_given_step": partial_spearman(point.loc[have, k], gain, steps) if k != "sft_step" else np.nan,
                "partial_lo": np.nanquantile(pdraws, 0.025) if k != "sft_step" else np.nan,
                "partial_hi": np.nanquantile(pdraws, 0.975) if k != "sft_step" else np.nan,
            }
        )
    c = pd.DataFrame(rows).sort_values("rho", key=abs, ascending=False)
    c.to_csv(root / "correlations.csv", index=False)
    print(f"\nSpearman with GRPO gain over {len(have)} checkpoints {have} (95% paired bootstrap over prompts):")
    with pd.option_context("display.width", 250, "display.float_format", "{:+.2f}".format):
        print(c.to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("set", choices=["grpo", "eval"])
    r.add_argument("out")
    r.add_argument("--rollouts", type=int, default=16)
    sub.add_parser("rescore").add_argument("root")
    a = sub.add_parser("analyze")
    a.add_argument("root")
    a.add_argument("--labels")
    a.add_argument("--label", default="gain_step100", help="which label in a readiness_labels.py file")
    a.add_argument("--boot", type=int, default=1000)
    args = p.parse_args()
    {"build": lambda: build(), "run": lambda: run(args), "analyze": lambda: analyze(args), "rescore": lambda: rescore(args)}[args.cmd]()


if __name__ == "__main__":
    main()
