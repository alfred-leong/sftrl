"""Post-SFT learnability probe for the SFT->RL transition-signal study.

For ONE merged SFT dose policy, sample N completions per held-out IFEval prompt
(at the RL sampling temperature) and score each with the SAME vendored IFEval
verifier the GRPO reward uses. Emits per-dose aggregate signals that a static
task-accuracy eval is blind to:

  * mean_follow            : mean per-instruction satisfaction (== the dense RL
                             reward mean; should track task accuracy / saturate)
  * prompt_pass_rate       : fraction of samples that satisfy ALL instructions
  * learnable_band_frac    : fraction of PROMPTS with 0 < prompt_pass_rate < 1
                             (the GRPO-addressable set -- the hypothesised signal)
  * grad_available_frac    : fraction of prompts whose N dense rewards have std>0
                             (a group with zero std yields no GRPO gradient)
  * mean_reward_std        : mean over prompts of the dense-reward std within the
                             N-sample group (raw amount of GRPO signal)
  * pass_at_k              : unbiased pass@k for k = 1,2,4,...,N, estimated from the
                             same N samples (Study E's headline SFT-axis metric at
                             k=100; free extra resolution below that)

Run one policy per process so vLLM frees the GPU cleanly between doses.
Usage: probe_learnability.py <policy_dir> <out_json> [--n 16]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

# vendored IFEval verifiers (identical to the GRPO rewards)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sft2rl.rl.rewards.ifeval_reward import _follow_fraction  # noqa: E402
from sft2rl.rl.rewards.ifeval_rlvr import score_one as rlvr_score_one  # noqa: E402
# math scorer (same math-verify subprocess primitive the GRPO math reward uses)
from sft2rl.rl.rewards.math_reward import (  # noqa: E402
    _score_one as math_score_one, _TIMEOUT as MATH_TIMEOUT, _MAX_WORKERS as MATH_WORKERS,
    _gsm8k_score)

from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from math import exp  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

# Study B (google/IFEval prompts, fractional reward over 1-3 instructions).
VAL_B = "/external2/alfred/sft2rl-transition-signal/rl_data-qwen3base/val"
# Study C (RLVR-IFeval prompts, ONE constraint each -> binary reward).
VAL_C = "/external2/alfred/sft2rl-transition-signal/rl_data-ifonly/val"
# Study D (DeepScaleR math prompts, \boxed{} verifiable -> binary reward).
VAL_MATH = "/external2/alfred/sft2rl-transition-signal/rl_data-math/val"


# pass@k / group statistics live in a stdlib-only module so the analyzers can
# import them under a bare `python3` (no vLLM). Re-exported here because
# tests/test_passk.py imports pass_at_k / pass_at_k_curve from this script.
from sft2rl.passk_math import (  # noqa: E402
    pass_at_k, pass_at_k_curve, k_curve, group_metrics)  # noqa: F401


def _load_rows(val_dir: str, source: str) -> list[dict]:
    """Rows carrying `source`, from a save_to_disk dir OR a .jsonl / .jsonl.gz file.

    The JSONL branch is not a convenience: a probe set written by datasets 4.x raises
    inside `load_from_disk` on the 2.x that ships in several of the lab envs, and the
    env that has vLLM is not the env that has a current datasets. Reading the JSONL
    the same directory carries sidesteps the version entirely -- the rows are the same
    rows, and the ORDER is the file's order, which is what defines prompt_idx.

    `datasets` is imported lazily so the JSONL path needs it not at all.
    """
    if val_dir.endswith((".jsonl", ".jsonl.gz")):
        op = gzip.open if val_dir.endswith(".gz") else open
        with op(val_dir, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        from datasets import load_from_disk
        rows = list(load_from_disk(val_dir))
    return [r for r in rows if r.get("source") == source]


def _first_gen_nll(out) -> tuple[float | None, int]:
    """Mean per-token NLL of the FIRST generation for one prompt.

    This is the "validation loss" leg of the probe. There is no reference CoT to score
    against -- DAPO rows carry only a short gold `answer` -- so the target is the
    model's own first sample, making this a self-perplexity: how confident the policy
    is in what it actually produces at the RL sampling temperature.

    Sampling is temperature 1.0 / top_p 1.0, so the sampled-token logprobs ARE the
    model's logprobs; no truncation or rescaling to undo. Reads the per-token logprobs
    vLLM returns under `logprobs=0`, falling back to `cumulative_logprob` on builds
    that omit the per-token table.

    Returns (mean_nll, n_tokens); (None, 0) if the generation is empty or vLLM
    returned no logprobs at all -- never a silently wrong 0.0.
    """
    comp = out.outputs[0]
    ntok = len(comp.token_ids)
    if ntok == 0:
        return None, 0
    lps = getattr(comp, "logprobs", None)
    if lps:
        total = 0.0
        used = 0
        for tok_id, step in zip(comp.token_ids, lps):
            if not step:
                continue
            entry = step.get(tok_id)
            if entry is None:
                continue
            total += entry.logprob if hasattr(entry, "logprob") else float(entry)
            used += 1
        if used:
            return -total / used, used
    cum = getattr(comp, "cumulative_logprob", None)
    if cum is not None:
        return -float(cum) / ntok, ntok
    return None, 0


def _token_logprobs(comp, topk: int, store: str = "topk") -> dict | None:
    """Per-token logprob record for one completion, for the uncertainty side-channel.

    Returns None when vLLM handed back no per-token table (older builds under
    logprobs=0), so a missing distribution is distinguishable from a flat one --
    an entropy estimate silently computed over zeros would look maximally confident.

    Shapes, per position i of the completion:
        token_id[i]        the sampled token
        sampled_logprob[i] its logprob (None if vLLM omitted that position)

    then, when topk > 0, EITHER the raw table (store="topk"):
        topk_ids[i]        top-k vocabulary ids, descending by logprob
        topk_logprobs[i]   their logprobs

    OR its entropy reduction (store="entropy"), which is what a long run should
    prefer -- the table is ~40x larger than the two numbers actually consumed:
        token_entropy[i]   -sum_j p_ij log p_ij over the returned entries, in nats
        token_tail_mass[i] 1 - sum_j p_ij, the mass the table did not capture

    Keeping BOTH of those, rather than the entropy alone, is what makes the
    reduction lossless for the metrics: the truncated entropy is a lower bound on
    the true step entropy, and the renormalised variant is recoverable exactly as
    H/(1-t) + log(1-t). Only per-token identities (which token was runner-up) are
    given up.

    vLLM returns k+1 entries when the sampled token falls outside the top k, so the
    inner lists are NOT guaranteed to be exactly length k. Consumers must not assume
    a rectangular array. Every entry returned is used in the entropy and the tail
    mass; including the k+1'th only tightens the bound.
    """
    lps = getattr(comp, "logprobs", None)
    if not lps:
        return None
    ids = list(comp.token_ids)
    sampled: list[float | None] = []
    tk_ids: list[list[int]] = []
    tk_lps: list[list[float]] = []
    ent: list[float | None] = []
    tail: list[float | None] = []
    for tok_id, step in zip(ids, lps):
        if not step:
            # A position vLLM omitted stays None in every column -- never 0.0, which
            # would read as "probability 1" for the logprob and "certain" for the
            # entropy.
            sampled.append(None)
            if topk > 0:
                if store == "entropy":
                    ent.append(None)
                    tail.append(None)
                else:
                    tk_ids.append([])
                    tk_lps.append([])
            continue
        entry = step.get(tok_id)
        sampled.append(
            (entry.logprob if hasattr(entry, "logprob") else float(entry))
            if entry is not None else None)
        if topk > 0:
            # Sort explicitly: dict order is an implementation detail of the vLLM
            # build, and "descending by logprob" is part of this file's contract.
            pairs = sorted(
                ((int(t), (e.logprob if hasattr(e, "logprob") else float(e)))
                 for t, e in step.items()),
                key=lambda p: p[1], reverse=True)
            if store == "entropy":
                # -sum exp(lp)*lp and the captured mass, in one pass over the row.
                h = 0.0
                z = 0.0
                for _, v in pairs:
                    pv = exp(v)
                    z += pv
                    h -= pv * v
                ent.append(round(h, 5))
                # 6 dp, not 5: the tail runs ~1e-3 on a confident policy, where 5 dp
                # would leave it with two significant figures.
                tail.append(round(min(1.0, max(0.0, 1.0 - z)), 6))
            else:
                tk_ids.append([t for t, _ in pairs])
                tk_lps.append([round(v, 5) for _, v in pairs])
    rec = {"token_ids": ids,
           "sampled_logprob": [None if v is None else round(v, 5) for v in sampled]}
    if topk > 0:
        if store == "entropy":
            rec["token_entropy"] = ent
            rec["token_tail_mass"] = tail
        else:
            rec["topk_ids"] = tk_ids
            rec["topk_logprobs"] = tk_lps
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy_dir")
    ap.add_argument("out_json")
    ap.add_argument("--n", type=int, default=16, help="samples per prompt")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--scorer", choices=("google", "rlvr", "math", "gsm8k"), default="google",
                    help="google = fractional google/IFEval reward (Study B); "
                         "rlvr = binary RLVR-IFeval reward (Study C); "
                         "math = binary \\boxed{} math-verify reward (Study D)")
    ap.add_argument("--val_dir", default=None,
                    help="defaults to the val set matching --scorer")
    ap.add_argument("--save_completions", default=None,
                    help="write a gzipped JSONL of the generations beside the summary "
                         "(default: <out_json>.completions.jsonl.gz). Pass 'none' to "
                         "disable. A 10k-generation sweep costs GPU-hours and the "
                         "summary keeps only aggregates, so questions like 'why is "
                         "terminated_frac zero' are otherwise unanswerable without "
                         "regenerating everything.")
    ap.add_argument("--save_text_per_prompt", type=int, default=2,
                    help="how many completions per prompt to keep FULL TEXT for. "
                         "Metadata (finish_reason, length, score) is kept for all of "
                         "them regardless -- that is what termination questions need, "
                         "and it is ~1000x smaller than the text.")
    # ---- uncertainty/entropy side-channel (see src/sft2rl/uncertainty.py) ----
    # Storing raw LOGITS is not an option: 151,936 vocab x bf16 x ~6k tokens x 10k
    # samples is ~18 PB per dose. Top-k logprobs are the tractable stand-in --
    # ~9.6 GB/dose at k=20, ~2.4 GB at k=5, ~240 MB for the sampled token alone.
    ap.add_argument("--save_logprobs", default=None,
                    help="write per-token logprobs to a gzipped JSONL sidecar "
                         "(default when --logprobs_topk > 0: "
                         "<out_json>.logprobs.jsonl.gz). Pass 'none' to disable.")
    ap.add_argument("--chunk_prompts", type=int, default=0,
                    help="generate in chunks of this many PROMPTS, streaming each "
                         "chunk's logprobs to disk before generating the next. 0 = "
                         "one generate() call (the old behaviour). With "
                         "--logprobs_topk 20 at n=100 a full dose held in memory is "
                         "~300+ GB of Python logprob objects -- four concurrent doses "
                         "exhausted a 1.5 TB box and thrashed it (2026-08-10); ~20 "
                         "bounds the peak at roughly 40 GB per chunk. Sampling is "
                         "unaffected (no seed is set; chunks sample independently "
                         "exactly as one call would). Cost: the engine drains at "
                         "each chunk boundary, so a long-tail completion stalls the "
                         "chunk -- prefer fewer, larger chunks over many small ones.")
    ap.add_argument("--logprobs_topk", type=int, default=0,
                    help="how many top-vocabulary logprobs to keep PER TOKEN. 0 keeps "
                         "only the sampled token's logprob (what first_gen_nll uses, "
                         "already computed, ~240 MB/dose). >0 also keeps the top-k "
                         "table needed to estimate mean token entropy; cost is "
                         "~0.5 GB/dose per unit of k, so 5-20 is the usable range. "
                         "NOTE vLLM returns k+1 entries when the sampled token is "
                         "outside the top k.")
    ap.add_argument("--logprobs_store", choices=("topk", "entropy"), default="topk",
                    help="what to write per token when --logprobs_topk > 0. 'topk' "
                         "keeps the raw table (~0.5 GB/dose per unit of k). 'entropy' "
                         "reduces each position to its entropy + tail mass at "
                         "generation time and keeps only those two floats beside the "
                         "sampled-token logprob -- ~40x smaller at k=20, and lossless "
                         "for every metric that consumes the table as a distribution "
                         "(the renormalised entropy is recoverable as H/(1-t)+log(1-t)). "
                         "Choose 'topk' only if you need per-token vocabulary identities.")
    ap.add_argument("--source", default=None,
                    help="dataset `source` column to filter on; defaults to the one "
                         "matching --scorer. Study E needs --source math_dapo_proc, "
                         "whose DAPO rows are graded by the same math scorer as "
                         "Study D's math_deepscaler.")
    ap.add_argument("--max_prompt_tokens", type=int, default=512,
                    help="drop longer prompts, mirroring GRPO's _filter_long_prompts "
                         "so the probe scores the SAME population RL trains on "
                         "(RLVR-IFeval: ~15%% of prompts exceed 512)")
    ap.add_argument("--max_tokens", type=int, default=1024,
                    help="completion length cap (raise to 2048 for competition math, "
                         "whose solutions run past 1024)")
    ap.add_argument("--gpu_mem_util", type=float, default=0.9,
                    help="vLLM gpu_memory_utilization. 0.9 claims ~40GB of an L40 even "
                         "for a 0.6B policy, which collides with other users on a shared "
                         "box; 0.3-0.4 is ample for a small model with a short context.")
    ap.add_argument("--max_model_len", type=int, default=2048,
                    help="vLLM context window. MUST be >= max_prompt_tokens + "
                         "max_tokens or long completions are silently cut short "
                         "(Study E long-CoT uses 9216 = 768 + 8192 + margin)")
    args = ap.parse_args()
    if args.logprobs_store == "entropy" and args.logprobs_topk <= 0:
        raise SystemExit(
            "--logprobs_store entropy needs --logprobs_topk > 0: the entropy is "
            "computed FROM the top-k table, and at topk=0 vLLM returns only the "
            "sampled token's logprob, which says nothing about the distribution.")
    if args.max_model_len < args.max_prompt_tokens + args.max_tokens:
        raise SystemExit(
            f"--max_model_len {args.max_model_len} < --max_prompt_tokens "
            f"{args.max_prompt_tokens} + --max_tokens {args.max_tokens}: completions "
            f"would be truncated by the context window rather than by the sampler.")

    # The scorer says HOW to grade; the source says WHICH rows to grade. They were
    # 1:1 through Study D, but Study E scores math_dapo_proc rows with the same math
    # scorer, so the source has to be overridable. Defaults preserve the old behaviour.
    src_name = args.source or {
        "google": "ifeval", "rlvr": "ifeval_rlvr", "math": "math_deepscaler",
        "gsm8k": "math_gsm8k"}[args.scorer]
    val_dir = args.val_dir or {"google": VAL_B, "rlvr": VAL_C, "math": VAL_MATH,
                               "gsm8k": None}[args.scorer]
    if val_dir is None:
        raise SystemExit("--scorer gsm8k has no default val set; pass --val_dir")

    rows = _load_rows(val_dir, src_name)
    if not rows:
        raise SystemExit(f"no rows with source={src_name} in {val_dir}")
    tok = AutoTokenizer.from_pretrained(args.policy_dir)

    prompts, meta = [], []
    n_dropped = 0
    for r in rows:
        text = tok.apply_chat_template(
            r["prompt"], tokenize=False, add_generation_prompt=True)
        # NB: apply_chat_template(tokenize=True) returns a BatchEncoding, whose len()
        # is the number of KEYS -- tokenize the rendered string instead.
        if len(tok(text, add_special_tokens=False)["input_ids"]) > args.max_prompt_tokens:
            n_dropped += 1
            continue
        prompts.append(text)
        user = next((m["content"] for m in r["prompt"] if m["role"] == "user"), "")
        if args.scorer == "google":
            meta.append({
                "instr": json.loads(r["ifeval_instructions"]),
                "kw": json.loads(r["ifeval_kwargs"]),
                "user": user,
            })
        elif args.scorer == "rlvr":
            meta.append({"gt": r["ifeval_rlvr_gt"], "user": user})
        else:  # math
            meta.append({"answer": r["answer"], "user": user})

    llm = LLM(model=args.policy_dir, tensor_parallel_size=args.tp,
              dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem_util, enforce_eager=False)
    # logprobs=0 returns the logprob of each SAMPLED token (no top-k table), which is
    # what the first-generation NLL below needs. It does not alter sampling -- same
    # seed, same temperature, same completions -- it only asks vLLM to hand back the
    # logprobs it already computed, so the pass@k numbers are unaffected.
    # --logprobs_topk widens that table for the uncertainty side-channel. It still does
    # not change WHAT is sampled (same temperature, same top_p, same RNG draw) -- vLLM
    # only reports more of the distribution it already computed -- so pass@k from a
    # top-k run is directly comparable to a run without it.
    sp = SamplingParams(n=args.n, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens,
                        logprobs=max(0, args.logprobs_topk))

    # OPT-IN, unlike --save_completions. This sidecar is 1-2 orders of magnitude larger
    # and only the uncertainty work needs it; defaulting it on would silently add tens
    # of GB to every dose of a running sweep.
    # An explicit --save_logprobs none wins over --logprobs_topk: "do not write it"
    # should not be overridden by a width setting.
    want_lp = ((args.save_logprobs or "").lower() != "none"
               and ((args.save_logprobs or "") != "" or args.logprobs_topk > 0))
    # The logprobs sidecar is streamed DURING generation rather than buffered: at
    # topk=20/n=100 the records for one dose dwarf everything else in RAM, and both
    # the vLLM output objects and their converted rows being alive at once is what
    # thrashed the box on 2026-08-10. A partial file from a crashed run is harmless:
    # the summary JSON is the resume sentinel, and rewriting opens with mode "wt".
    lp_path = None
    n_lp_missing = 0
    lf = None
    if want_lp:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        lp_path = (args.save_logprobs
                   if args.save_logprobs and args.save_logprobs.lower() != "none"
                   else args.out_json + ".logprobs.jsonl.gz")
        lf = gzip.open(lp_path, "wt", encoding="utf-8")
        lf.write(json.dumps({"_meta": {
            "policy": args.policy_dir, "source": src_name,
            "n_prompts": len(prompts), "n_samples_each": args.n,
            "logprobs_topk": max(0, args.logprobs_topk),
            "logprobs_store": args.logprobs_store,
            "temperature": 1.0, "top_p": 1.0,
            "note": "Joins to the completions dump on (prompt_idx, sample_idx). "
                    "Sampling is temperature 1.0 / top_p 1.0, so these are the "
                    "model's true logprobs -- no truncation or rescaling to undo. "
                    "Missing positions are null, never 0.0. "
                    "store=topk: topk lists may hold k+1 entries when the sampled "
                    "token fell outside the top k, and are NOT rectangular. "
                    "store=entropy: token_entropy is the TRUNCATED top-k entropy in "
                    "nats (a lower bound on the true step entropy) and "
                    "token_tail_mass the mass the table missed; the renormalised "
                    "entropy is H/(1-t) + log(1-t).",
        }}) + "\n")

    # collect completion texts per prompt + termination
    texts = []            # per-prompt list of completion strings
    finish = []           # per-prompt list of finish_reason ('stop' = EOS, 'length' = cap)
    lengths = []          # per-prompt list of completion token counts
    n_terminated = 0
    n_total = 0
    first_nlls = []       # per-prompt mean token NLL of generation #1
    first_ntoks = []      # its length, so we can also weight by token
    chunk = args.chunk_prompts if args.chunk_prompts > 0 else len(prompts)
    for start in range(0, len(prompts), chunk):
        outs = llm.generate(prompts[start:start + chunk], sp)
        for oi, out in enumerate(outs):
            pi = start + oi
            row, frow, lrow = [], [], []
            for ci, comp in enumerate(out.outputs):
                row.append(comp.text)
                frow.append(comp.finish_reason)
                lrow.append(len(comp.token_ids))
                if lf is not None:
                    rec = _token_logprobs(comp, max(0, args.logprobs_topk),
                                          args.logprobs_store)
                    if rec is None:
                        n_lp_missing += 1
                    else:
                        lf.write(json.dumps({"prompt_idx": pi, "sample_idx": ci,
                                             **rec}) + "\n")
                n_total += 1
                n_terminated += int(comp.finish_reason == "stop")
            texts.append(row)
            finish.append(frow)
            lengths.append(lrow)
            # "Validation loss" on this prompt = mean token NLL of the FIRST generation.
            # temperature 1.0 / top_p 1.0 means the sampled logprobs are the model's true
            # logprobs (no truncation or rescaling), so this is a well-defined NLL rather
            # than a logprob under a distorted sampling distribution.
            nll, ntok = _first_gen_nll(out)
            if nll is not None:
                first_nlls.append(nll)
                first_ntoks.append(ntok)
        del outs  # free this chunk's logprob objects before generating the next
    if lf is not None:
        lf.close()
        print(f"Wrote per-token logprobs to {lp_path} "
              f"({os.path.getsize(lp_path) / 1e9:.2f} GB)")

    # per-prompt: list of N dense reward fractions
    if args.scorer == "gsm8k":
        # Exact numeric match on the answer after the last `####` (falling back to the
        # last number in the text) -- the format these prompts actually ask for, and
        # what the checkpoint author used ("greedy decoding + exact match"). In-process:
        # no subprocess per completion, and no math-verify/ANTLR dependency.
        per_prompt = [[_gsm8k_score(m["answer"], t) for t in row]
                      for row, m in zip(texts, meta)]
    elif args.scorer == "math":
        # math-verify is CPU-bound (sympy) -> score all completions concurrently in
        # throwaway subprocesses (same primitive + pool the GRPO math reward uses).
        flat = [(pi, ci, texts[pi][ci], meta[pi]["answer"])
                for pi in range(len(meta)) for ci in range(len(texts[pi]))]
        scores = {}
        with ThreadPoolExecutor(max_workers=MATH_WORKERS) as ex:
            futs = {ex.submit(math_score_one, ans, txt, MATH_TIMEOUT): (pi, ci)
                    for pi, ci, txt, ans in flat}
            for fut, key in futs.items():
                try:
                    scores[key] = fut.result()
                except Exception:  # noqa: BLE001
                    scores[key] = 0.0
        per_prompt = [[scores[(pi, ci)] for ci in range(len(texts[pi]))]
                      for pi in range(len(meta))]
    else:
        per_prompt = []
        for row, m in zip(texts, meta):
            if args.scorer == "google":
                per_prompt.append([_follow_fraction(r, m["instr"], m["kw"], m["user"]) for r in row])
            else:
                per_prompt.append([rlvr_score_one(r, m["gt"]) for r in row])

    import statistics as st
    N = args.n
    mean_follow = st.mean(f for fs in per_prompt for f in fs)
    prompt_pass = [sum(1 for f in fs if f >= 0.999) / len(fs) for fs in per_prompt]
    prompt_pass_rate = st.mean(prompt_pass)
    learnable_band = st.mean(1.0 if 0.0 < p < 1.0 else 0.0 for p in prompt_pass)
    stds = [st.pstdev(fs) if len(fs) > 1 else 0.0 for fs in per_prompt]
    grad_available = st.mean(1.0 if s > 1e-9 else 0.0 for s in stds)
    mean_reward_std = st.mean(stds)

    # First-generation NLL. Left as None rather than 0.0 if vLLM returned no logprobs,
    # so a missing measurement cannot be mistaken for a confident policy.
    if first_nlls:
        first_gen_nll = st.mean(first_nlls)
        tot_tok = sum(first_ntoks)
        first_gen_nll_tw = (sum(n * t for n, t in zip(first_nlls, first_ntoks)) / tot_tok
                            if tot_tok else None)
        first_gen_ppl = exp(first_gen_nll)
    else:
        first_gen_nll = first_gen_nll_tw = first_gen_ppl = None

    # pass@k. `correct` counts fully-correct completions per prompt (the same >=0.999
    # criterion prompt_pass_rate uses), so pass@k and prompt_pass_rate agree by
    # construction: pass@1 == prompt_pass_rate.
    correct_counts = [sum(1 for f in fs if f >= 0.999) for fs in per_prompt]
    passk = pass_at_k_curve(correct_counts, N)

    res = {
        "policy": args.policy_dir,
        "scorer": args.scorer,
        "val_dir": val_dir,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_tokens": args.max_tokens,
        "n_dropped_long_prompts": n_dropped,
        "n_prompts": len(per_prompt),
        "n_samples_each": N,
        "mean_follow": mean_follow,
        "prompt_pass_rate": prompt_pass_rate,
        "learnable_band_frac": learnable_band,
        "grad_available_frac": grad_available,
        "mean_reward_std": mean_reward_std,
        "terminated_frac": n_terminated / max(1, n_total),
        # "Validation loss" on the same frozen prompts: mean over prompts of the mean
        # per-token NLL of each prompt's FIRST generation. Prompt-averaged (every
        # prompt weighs the same, matching every other metric here) and, separately,
        # token-weighted -- the two diverge when the policy's long generations are
        # systematically more or less confident than its short ones, which is exactly
        # what changes along the SFT dose axis.
        "first_gen_nll": first_gen_nll,
        "first_gen_nll_token_weighted": first_gen_nll_tw,
        "first_gen_ppl": first_gen_ppl,
        "first_gen_nll_n_prompts": len(first_nlls),
        "first_gen_mean_len": (st.mean(first_ntoks) if first_ntoks else None),
        "pass_at_k": passk,
        # Same n samples, re-read at every GRPO group size k. The k=8 row is the one
        # that describes the regime GRPO actually trains in (num_generations: 8).
        "by_k": group_metrics(correct_counts, N),
        "prompt_pass_hist": prompt_pass,
        "correct_counts": correct_counts,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    # Persist the generations themselves. Written BEFORE the summary JSON, because the
    # summary is the resume sentinel -- if this crashed after the sentinel appeared, the
    # dose would be skipped forever with no completions on disk.
    if (args.save_completions or "").lower() != "none":
        comp_path = args.save_completions or (args.out_json + ".completions.jsonl.gz")
        keep = args.save_text_per_prompt
        with gzip.open(comp_path, "wt", encoding="utf-8") as cf:
            cf.write(json.dumps({"_meta": {
                "policy": args.policy_dir, "scorer": args.scorer, "source": src_name,
                "n_prompts": len(per_prompt), "n_samples_each": N,
                "max_tokens": args.max_tokens,
                "text_kept_per_prompt": keep,
                "note": "score is the same >=0.999-is-correct reward pass@k uses; "
                        "finish_reason 'length' means the 8192 cap was hit rather "
                        "than EOS emitted.",
            }}) + "\n")
            for pi in range(len(per_prompt)):
                for ci in range(len(texts[pi])):
                    rec = {
                        "prompt_idx": pi,
                        "sample_idx": ci,
                        "finish_reason": finish[pi][ci],
                        "n_tokens": lengths[pi][ci],
                        "score": per_prompt[pi][ci],
                    }
                    if ci < keep:
                        rec["text"] = texts[pi][ci]
                        rec["answer"] = meta[pi].get("answer")
                    cf.write(json.dumps(rec) + "\n")
        res["completions_file"] = comp_path
        print(f"Wrote completions to {comp_path}")

    # The per-token logprobs sidecar was already streamed to disk during generation
    # (see above); the summary just records where it went.
    if want_lp:
        res["logprobs_file"] = lp_path
        res["logprobs_topk"] = max(0, args.logprobs_topk)
        res["logprobs_store"] = args.logprobs_store
        if n_lp_missing:
            res["logprobs_missing"] = n_lp_missing
            print(f"WARNING: {n_lp_missing} completions had no per-token logprobs")

    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("prompt_pass_hist", "correct_counts")},
                     indent=2))


if __name__ == "__main__":
    main()
