#!/usr/bin/env python
"""Embed probe completions with the dose's own policy model, for `umpire`.

    python scripts/embed_completions.py \
        $UNC/bs128head-p60-n100.json.completions.jsonl.gz \
        --policy $RUNS/bs128head/p60 --base $RUNS/Qwen3-4B-Base

Writes `<base>.embeddings.npz`, which `uncertainty.load_prompt_samples` joins by name
into `Sample.embedding`. A second read-only pass over the dumps, because vLLM serves
generation and not pooling; logprobs still come from vLLM, nothing here recomputes them.

Four variants per sample: `final` / `full` (extracted answer / whole completion) and each
`*_with_prompt`. Measured on p60: `full_with_prompt` reproduces `full` to 3 decimals (a
~6,000-token completion swamps a ~300-token prompt in a mean-pool) and
`final_with_prompt` is degenerate (the prompt is shared across a prompt's k samples, so
the vectors go near-parallel and umpire's log-det pins to its floor). The prompt-free
variants are the ones with dynamic range.

ENCODER. `--policy` defaults to the summary JSON's policy, i.e. THIS dose's checkpoint,
mean-pooled over the last hidden state -- the generator's own representation space, which
is what umpire's log-det term is about. The cost is that every dose embeds in a different
space, so a dose curve moves partly because the encoder moved; that is recorded as
`meta.cross_dose_comparable`. Pass the same `--policy` for every dose to avoid it.

The runs-openr1 dose dirs are LoRA adapters, not merged models: the base is loaded, the
adapter merged in (exact at alpha/r = 1, no dora/rslora), and the trunk kept. lm_head was
trained and is discarded, which costs nothing because pooling never reaches it. p00 is the
raw base and needs no adapter.

PROMPT ALIGNMENT. The dump stores no prompt text, so prompts are rebuilt by replaying
probe_learnability.py (val_dir + source + chat template + max_prompt_tokens, all read
from the summary JSON and the dump's `_meta`). The rebuild is then verified against the
gold `answer` the dump records per sample, and the script refuses to write on a mismatch
-- embedding completions against the wrong question is silent, permanent corruption.
Only the *_with_prompt variants need any of this.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sft2rl.uncertainty import DEFAULT_UNC_DIR, load_prompt_samples  # noqa: E402

VARIANTS = ("final", "final_with_prompt", "full", "full_with_prompt")

# Both answer formats math_reward.py names for this mixture. NOTE this DISAGREES with
# math-verify on ~8% of no-answer samples (446 of p60's 10k score correct while this finds
# nothing): math-verify parses answers out of free text that these patterns miss. Switch to
# its parser if the extraction has to agree with the reward.
_ANSWER_RE = re.compile(r"Answer:\s*\$?([^\n$]+?)\$?\s*$", re.MULTILINE)


def extract_final_answer(text: str) -> str | None:
    """The completion's own final answer, or None if it never produced one.

    Last `\\boxed{...}` (brace-matched, so nested `\\frac{a}{b}` survives), else the last
    `Answer: x` line. ~92% of length-capped completions have neither, and those get an
    empty `final` embedding rather than a fabricated one.
    """
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        for j in range(idx + len("\\boxed{") - 1, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    inner = text[idx + len("\\boxed{"):j].strip()
                    return inner or None
        return None                      # unclosed brace: the cap cut it off mid-answer
    hits = _ANSWER_RE.findall(text)
    if hits:
        return hits[-1].strip() or None
    return None


def rebuild_prompts(val_dir: str, source: str, policy_dir: str,
                    max_prompt_tokens: int) -> tuple[list[str], list[dict]]:
    """Replay probe_learnability.py's prompt build. Order defines prompt_idx."""
    from transformers import AutoTokenizer

    # Same two-format read as probe_learnability._load_rows, and for the same reason:
    # the probe set may be a .jsonl (a datasets-4.x save_to_disk dir cannot be read by
    # the datasets 2.x in the env that has the GPU stack). The ORDER of rows defines
    # prompt_idx, so both branches must preserve file/dataset order.
    if val_dir.endswith((".jsonl", ".jsonl.gz")):
        import gzip as _gzip
        op = _gzip.open if val_dir.endswith(".gz") else open
        with op(val_dir, "rt", encoding="utf-8") as f:
            all_rows = [json.loads(line) for line in f if line.strip()]
    else:
        from datasets import load_from_disk
        all_rows = list(load_from_disk(val_dir))
    rows = [r for r in all_rows if r.get("source") == source]
    if not rows:
        raise SystemExit(f"no rows with source={source} in {val_dir}")
    tok = AutoTokenizer.from_pretrained(policy_dir)

    prompts: list[str] = []
    meta: list[dict] = []
    for r in rows:
        text = tok.apply_chat_template(
            r["prompt"], tokenize=False, add_generation_prompt=True)
        if len(tok(text, add_special_tokens=False)["input_ids"]) > max_prompt_tokens:
            continue
        prompts.append(text)
        meta.append({"answer": r.get("answer"),
                     "user": next((m["content"] for m in r["prompt"]
                                   if m["role"] == "user"), "")})
    return prompts, meta


def read_meta(completions_path: str) -> dict:
    """The dump's `_meta` row (first line) -- source, n_prompts, text_kept_per_prompt."""
    with gzip.open(completions_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if "_meta" in rec:
                    return rec["_meta"]
                break
    raise SystemExit(f"{completions_path} has no _meta row; is it a completions dump?")


def summary_path_for(completions_path: str) -> str:
    suffix = ".completions.jsonl.gz"
    if not completions_path.endswith(suffix):
        raise SystemExit(f"expected a path ending in {suffix}, got {completions_path}")
    return completions_path[:-len(suffix)]


def _load(cls, path: str, kw: dict):
    """from_pretrained with flash-attention, falling back to sdpa like the probe does."""
    try:
        return cls.from_pretrained(path, attn_implementation="flash_attention_2", **kw)
    except Exception:                            # noqa: BLE001
        return cls.from_pretrained(path, attn_implementation="sdpa", **kw)


def resolve_base(policy_dir: str, base_arg: str | None) -> str | None:
    """Base model for a LoRA adapter dir, or None if `policy_dir` is a full model.

    The adapter's recorded `base_model_name_or_path` points at the machine that trained
    it and usually does not resolve, so `--base` overrides and the runs-openr1 layout
    (base dir beside the arm dir) is tried before giving up.
    """
    cfg = os.path.join(policy_dir, "adapter_config.json")
    if not os.path.exists(cfg):
        return None
    # safetensors reports an unreadable file as FileNotFoundError, so a mode-600 adapter
    # (which is how the dose dirs ship) would look like a missing checkpoint -- after the
    # base model is already on the GPU. Check readability before that.
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        weights = os.path.join(policy_dir, name)
        if os.path.exists(weights):
            if not os.access(weights, os.R_OK):
                import stat as _stat
                mode = _stat.filemode(os.stat(weights).st_mode)
                raise SystemExit(
                    f"{weights} exists but is not readable by you ({mode}). Ask its owner "
                    f"for `chmod g+r` (or copy it somewhere you can read); safetensors "
                    f"would otherwise report this as a missing file.")
            break
    if base_arg:
        return base_arg
    recorded = json.loads(Path(cfg).read_text(encoding="utf-8")).get(
        "base_model_name_or_path")
    candidates = [recorded] if recorded else []
    # runs-openr1/<arm>/<dose>/ with runs-openr1/Qwen3-4B-Base/ beside the arm.
    arm = Path(policy_dir).resolve().parent
    candidates += [str(p) for p in arm.parent.glob("*-Base")]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise SystemExit(
        f"{policy_dir} is a LoRA adapter but its base model was not found. It records "
        f"{recorded!r}, which does not exist here. Pass --base <base model dir>.")


class Encoder:
    """Mean- or last-pooled last hidden state of a causal LM, L2-normalised."""

    def __init__(self, policy_dir: str, pooling: str = "mean",
                 dtype: str = "bfloat16", device: str = "cuda", max_len: int = 9216,
                 load_model: bool = True, base_dir: str | None = None):
        from transformers import AutoTokenizer

        self.pooling = pooling
        self.max_len = max_len
        # Tokenizer from the POLICY dir, not the base: the adapter dirs carry the
        # chat_template.jinja the run rendered its prompts with.
        self.tok = AutoTokenizer.from_pretrained(policy_dir)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        # --dry_run wants the tokenizer (to recover text and count the token bill) but
        # not 4B parameters of weights.
        self.model = None
        self.dim = 0
        if not load_model:
            return

        import torch

        self.torch = torch
        kw = {"dtype": getattr(torch, dtype)}
        if base_dir is None:
            from transformers import AutoModel
            # AutoModel: the trunk's hidden states, with no 151,936-wide lm_head allocated.
            self.model = _load(AutoModel, policy_dir, kw)
        else:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM

            # The adapter is task_type CAUSAL_LM with lm_head in modules_to_save, so it
            # must attach to a ForCausalLM; the trunk is taken afterwards. Verified that
            # merge_and_unload leaves embed_tokens bit-identical to the base despite the
            # tie_word_embeddings warning it emits.
            base = _load(AutoModelForCausalLM, base_dir, kw)
            merged = PeftModel.from_pretrained(base, policy_dir).merge_and_unload()
            self.model = getattr(merged, "model", merged)
        self.model.eval().to(device)
        self.device = device
        self.dim = int(self.model.config.hidden_size)

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def encode(self, texts: list[str]):
        """-> float32 array (len(texts), dim), unit-norm rows."""
        torch = self.torch
        batch = self.tok(texts, add_special_tokens=False, padding=True,
                         truncation=True, max_length=self.max_len,
                         return_tensors="pt").to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        if self.pooling == "mean":
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        else:                                    # last non-pad position
            last = batch["attention_mask"].sum(1) - 1
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
        pooled = pooled.float()
        pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return pooled.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("completions", help="<name>.json.completions.jsonl.gz")
    ap.add_argument("--summary", default=None,
                    help="run summary JSON (default: the completions path minus "
                         "'.completions.jsonl.gz'). Supplies val_dir, "
                         "max_prompt_tokens and the policy.")
    ap.add_argument("--logprobs", default=None,
                    help="logprobs sidecar (default: auto by name). Only used to "
                         "detokenize completions whose text was not kept.")
    ap.add_argument("--policy", default=None,
                    help="encoder = this checkpoint (default: the summary's policy, "
                         "i.e. THIS dose). Pass the same one for every dose to get "
                         "cross-dose-comparable embeddings.")
    ap.add_argument("--base", default=None,
                    help="base model for a LoRA-adapter --policy (the runs-openr1 dose "
                         "dirs are adapters). Default: the adapter's recorded base if it "
                         "resolves, else a *-Base dir beside the arm dir.")
    ap.add_argument("--val_dir", default=None,
                    help="frozen probe set (default: the summary's val_dir). Override "
                         "when the dumps have been copied off the box that generated "
                         "them and the recorded absolute path no longer resolves. Only "
                         "needed for the *_with_prompt variants.")
    ap.add_argument("--out", default=None,
                    help="output .npz (default: <base>.embeddings.npz)")
    ap.add_argument("--variants", default=",".join(VARIANTS),
                    help=f"comma-separated subset of {','.join(VARIANTS)}")
    ap.add_argument("--pooling", choices=("mean", "last"), default="mean")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_len", type=int, default=None,
                    help="token cap per input (default: max_prompt_tokens + max_tokens "
                         "from the summary, i.e. no truncation of real data)")
    ap.add_argument("--batch_tokens", type=int, default=16384,
                    help="pad-inclusive token budget per forward pass")
    ap.add_argument("--max_prompts", type=int, default=None)
    ap.add_argument("--max_samples_per_prompt", type=int, default=None)
    ap.add_argument("--checkpoint_every", type=int, default=20,
                    help="rewrite <out>.partial.npz every N prompts (0 disables). A "
                         "full dose is hours of GPU; a crash should not cost all of it.")
    ap.add_argument("--resume", action="store_true",
                    help="reuse <out>.partial.npz and skip prompts already done")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true",
                    help="verify alignment, count inputs and report the token bill "
                         "without loading the model")
    args = ap.parse_args()

    import numpy as np

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        raise SystemExit(f"unknown variant(s) {bad}; choose from {list(VARIANTS)}")

    comp = args.completions
    if not os.path.exists(comp):
        from sft2rl.uncertainty import DEFAULT_UNC_DIR
        cand = str(DEFAULT_UNC_DIR / comp)
        if os.path.exists(cand):
            comp = cand
        else:
            raise SystemExit(f"no completions dump at {args.completions} or {cand}")

    base = summary_path_for(comp)
    out = args.out or base + ".embeddings.npz"
    partial = out + ".partial.npz"
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    summary_file = args.summary or base
    if not os.path.exists(summary_file):
        raise SystemExit(
            f"no summary JSON at {summary_file}; it carries val_dir and "
            f"max_prompt_tokens, which are needed to rebuild the prompts. "
            f"Pass --summary explicitly.")
    summary = json.loads(Path(summary_file).read_text(encoding="utf-8"))
    dump_meta = read_meta(comp)

    policy = args.policy or summary.get("policy")
    if not policy:
        raise SystemExit(f"{summary_file} records no policy; pass --policy")
    source = dump_meta.get("source")
    val_dir = args.val_dir or summary.get("val_dir")
    max_prompt_tokens = summary.get("max_prompt_tokens")
    max_len = args.max_len or (int(max_prompt_tokens or 768)
                               + int(summary.get("max_tokens", 8192)))

    # Only the *_with_prompt variants need the prompt TEXT, and therefore the val_dir
    # replay and the prompt_idx alignment check. A prompt-free variant embeds only what
    # the sample record itself carries, and umpire only ever groups by prompt_idx -- that
    # grouping is self-consistent whichever question the index names -- so a prompt-free
    # run cannot be corrupted by a misalignment and does not need the dataset at all.
    prompts: list[str] = []
    need_prompt = any(v.endswith("_with_prompt") for v in variants)
    if need_prompt:
        if not (source and val_dir and max_prompt_tokens):
            raise SystemExit(
                f"the *_with_prompt variants need source (dump _meta), val_dir and "
                f"max_prompt_tokens (summary); got source={source!r} val_dir={val_dir!r} "
                f"max_prompt_tokens={max_prompt_tokens!r}. Pass --val_dir, or drop to "
                f"--variants final,full which need neither.")
        if not os.path.exists(val_dir):
            raise SystemExit(
                f"val_dir {val_dir} does not exist on this box (the summary records the "
                f"path from the machine that generated the dumps). Pass --val_dir with a "
                f"local copy of the frozen probe set, or run --variants final,full.")
        print(f"rebuilding prompts from {val_dir} (source={source}, "
              f"max_prompt_tokens={max_prompt_tokens}) using {policy}'s tokenizer")
        prompts, pmeta = rebuild_prompts(val_dir, source, policy, int(max_prompt_tokens))
        n_expected = dump_meta.get("n_prompts") or summary.get("n_prompts")
        if n_expected is not None and len(prompts) != int(n_expected):
            raise SystemExit(
                f"rebuilt {len(prompts)} prompts but the run recorded {n_expected}; "
                f"prompt_idx would not line up. Check that {val_dir} is the frozen probe "
                f"set and that {policy} has the tokenizer the run used.")

        # ---- alignment check, before any GPU time is spent -------------------------
        checked = 0
        for ps in load_prompt_samples(comp, args.logprobs, max_prompts=args.max_prompts):
            gold = next((s.answer for s in ps.samples if s.answer is not None), None)
            if gold is None:
                continue
            want = pmeta[ps.prompt_idx]["answer"]
            if str(want) != str(gold):
                raise SystemExit(
                    f"prompt_idx {ps.prompt_idx}: dump says the gold answer is {gold!r} "
                    f"but the rebuilt row says {want!r}. prompt_idx does not line up -- "
                    f"refusing to embed completions against the wrong question.")
            checked += 1
        if checked == 0:
            raise SystemExit(
                "could not verify prompt alignment: no sample in the dump carries an "
                "`answer` (the run kept text for 0 samples?). Refusing to guess.")
        print(f"prompt alignment verified on {checked} prompts")

    done: set[tuple[int, int]] = set()
    rows: list[tuple[int, int]] = []
    vecs: dict[str, list] = {v: [] for v in variants}
    have: dict[str, list] = {v: [] for v in variants}
    if args.resume and os.path.exists(partial):
        with np.load(partial, allow_pickle=False) as z:
            for pi, ci in zip(z["prompt_idx"], z["sample_idx"]):
                rows.append((int(pi), int(ci)))
                done.add((int(pi), int(ci)))
            for v in variants:
                if v not in z.files:
                    raise SystemExit(
                        f"{partial} has no '{v}' array; it was written for a different "
                        f"--variants set. Delete it or drop --resume.")
                vecs[v] = [row for row in z[v]]
                have[v] = [bool(b) for b in z[f"has_{v}"]]
        print(f"resuming: {len(rows)} samples already embedded")

    base_dir = resolve_base(policy, args.base)
    if args.dry_run:
        print(f"loading {policy}'s tokenizer only (--dry_run)")
    else:
        print(f"loading encoder {policy} (pooling={args.pooling}, dtype={args.dtype})"
              + (f" as a LoRA adapter over {base_dir}" if base_dir else ""))
    enc = Encoder(policy, pooling=args.pooling, dtype=args.dtype,
                  device=args.device, max_len=max_len, load_model=not args.dry_run,
                  base_dir=base_dir)
    dim = enc.dim

    n_texts = 0
    n_tokens_est = 0
    n_no_text = 0
    n_no_final = 0
    t0 = time.time()
    n_prompts_done = 0

    meta_blob = {
        "policy": policy, "base": base_dir, "pooling": args.pooling,
        "dtype": args.dtype,
        "l2_normalised": True, "max_len": max_len, "variants": variants,
        "completions": os.path.abspath(comp), "summary": os.path.abspath(summary_file),
        "val_dir": val_dir if need_prompt else None, "source": source,
        "max_prompt_tokens": int(max_prompt_tokens) if max_prompt_tokens else None,
        "prompt_alignment_verified": need_prompt,
        "encoder_is_this_dose_policy": args.policy is None,
        # The one caveat a reader of the log-det curve must not miss.
        "cross_dose_comparable": args.policy is not None,
        "note": "prompt-free variants carry the between-sample variation; *_with_prompt "
                "share a ~700-token prefix across a prompt's k samples and will drive "
                "umpire's log-det term to its floor.",
    }

    def flush_partial() -> None:
        if args.checkpoint_every and rows and not args.dry_run:
            _write(partial, rows, vecs, have, variants, dim, meta_blob)
            print(f"  checkpoint -> {partial} ({len(rows)} samples)")


    for ps in load_prompt_samples(comp, args.logprobs, max_prompts=args.max_prompts):
        pending: list[tuple[str, int, str]] = []      # (variant, row_idx, text)
        for s in ps.samples:
            if args.max_samples_per_prompt is not None \
                    and s.sample_idx >= args.max_samples_per_prompt:
                continue
            if (s.prompt_idx, s.sample_idx) in done:
                continue
            text = s.text
            if text is None and s.token_ids:
                # Text was kept only for the first --save_text_per_prompt indices; the
                # vLLM logprobs sidecar still has the token ids for the rest.
                text = enc.tok.decode(s.token_ids, skip_special_tokens=True)
            if not text:
                n_no_text += 1
                text = None
            final = extract_final_answer(text) if text else None
            if text and final is None:
                n_no_final += 1

            row_idx = len(rows)
            rows.append((s.prompt_idx, s.sample_idx))
            prompt_text = prompts[s.prompt_idx] if need_prompt else ""
            for v in variants:
                body = final if v.startswith("final") else text
                full = None
                if body:
                    full = (prompt_text + body) if v.endswith("_with_prompt") else body
                vecs[v].append(None)
                have[v].append(full is not None)
                if full is not None:
                    pending.append((v, row_idx, full))
                    n_texts += 1
                    if args.dry_run:
                        n_tokens_est += min(max_len, enc.n_tokens(full))

        if not args.dry_run and pending:
            # Bucket by length so padding waste stays small, then batch to a token budget.
            pending.sort(key=lambda t: len(t[2]))
            batch: list[tuple[str, int, str]] = []
            longest = 0
            for item in pending:
                approx = enc.n_tokens(item[2])
                longest = max(longest, approx)
                if batch and longest * (len(batch) + 1) > args.batch_tokens:
                    _run_batch(enc, batch, vecs)
                    batch, longest = [], approx
                batch.append(item)
            if batch:
                _run_batch(enc, batch, vecs)

        n_prompts_done += 1
        rate = n_texts / max(1e-9, time.time() - t0)
        print(f"prompt {ps.prompt_idx}: {len(rows)} samples, {n_texts} vectors "
              f"({rate:.1f}/s)", flush=True)
        if args.checkpoint_every and n_prompts_done % args.checkpoint_every == 0:
            flush_partial()

    if args.dry_run:
        print(f"\nDRY RUN: {len(rows)} samples x {len(variants)} variants = {n_texts} "
              f"forward inputs, ~{n_tokens_est/1e6:.1f}M tokens "
              f"({n_no_text} samples had no recoverable text, {n_no_final} had no "
              f"extractable final answer)")
        return

    _write(out, rows, vecs, have, variants, dim, meta_blob)
    if os.path.exists(partial):
        os.remove(partial)
    print(f"\nWrote {out}: {len(rows)} samples, dim={dim}, variants={variants}")
    for v in variants:
        n = sum(have[v])
        print(f"  {v:18} {n}/{len(rows)} embedded")
    print(f"  {n_no_text} samples had no recoverable text; "
          f"{n_no_final} had no extractable final answer")


def _run_batch(enc: Encoder, batch: list[tuple[str, int, str]], vecs: dict) -> None:
    out = enc.encode([t for _, _, t in batch])
    for (variant, row_idx, _), vec in zip(batch, out):
        vecs[variant][row_idx] = vec


def _write(path: str, rows, vecs, have, variants, dim, meta_blob) -> None:
    import numpy as np

    arrays = {
        "prompt_idx": np.array([r[0] for r in rows], dtype=np.int32),
        "sample_idx": np.array([r[1] for r in rows], dtype=np.int32),
        "meta": np.array(json.dumps(meta_blob)),
    }
    for v in variants:
        col = vecs[v]
        stacked = np.zeros((len(col), dim), dtype=np.float16)
        for i, vec in enumerate(col):
            if vec is not None:
                stacked[i] = np.asarray(vec, dtype=np.float16)
        arrays[v] = stacked
        # An all-zero row is indistinguishable from a real one once written, so the mask
        # is what says "the pass ran and had nothing to embed" rather than "look, zeros".
        arrays[f"has_{v}"] = np.array(have[v], dtype=bool)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
