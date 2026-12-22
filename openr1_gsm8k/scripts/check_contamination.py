"""Study E gate: how much of each held-out benchmark appears in the training data?

Both training corpora are scraped from competition-math sources, and so are AIME/AMC.
Study D only ever checked MATH-500 against DeepScaleR (3/500); here the risk is
materially higher, so check all five benchmarks against BOTH training sets before
anything trains.

Two matchers, deliberately different in strictness:
  * exact   -- normalized-text equality (whitespace/latex/punctuation collapsed).
               Catches verbatim reuse.
  * near    -- token-level Jaccard >= --jaccard over a shingled bag of words, restricted
               to candidates sharing a rare-token bucket so it stays O(n) not O(n^2).
               Catches reformatted duplicates ("Compute" vs "Find the value of").

Writes eval/openr1/contamination.json with per-benchmark counts and the colliding pairs
so a human can eyeball whether a "near" hit is really the same problem.

    python scripts/check_contamination.py [--jaccard 0.8] [--limit-train N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from datasets import load_dataset  # noqa: E402

from sft2rl.text_norm import jaccard, norm_problem as norm, problem_tokens as toks  # noqa: E402

OUT = "/external2/alfred/sft2rl-transition-signal/eval/openr1/contamination.json"
# Blocklist consumed by rl/data.py::load_dapo_processed. Lives in the repo (not on
# /external2) so the decontamination that produced a run is auditable next to its config.
BLOCKLIST = os.path.join(os.path.dirname(__file__), "..", "configs", "rl", "openr1",
                         "decontam_blocklist.json")

# (label, hf_id, config, split, problem_field)
BENCHMARKS = [
    ("math500", "HuggingFaceH4/MATH-500", "default", "test", "problem"),
    ("minerva", "math-ai/minervamath", "default", "test", "question"),
    ("aime2024", "Maxwell-Jia/AIME_2024", "default", "train", "Problem"),
    ("aime2025", "math-ai/aime25", "default", "test", "problem"),
    ("amc23", "math-ai/amc23", "default", "test", "question"),
]

def _force_anonymous_hf() -> None:
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    open("/tmp/empty_hf_token", "w").close()
    os.environ["HF_TOKEN_PATH"] = "/tmp/empty_hf_token"


def load_training_texts(limit=None):
    """The two corpora a benchmark could leak into: the SFT set and the RL set."""
    from sft2rl.data.paper_datasets import DS_OPENR1_MATH
    from sft2rl.rl.data import DAPO_PROC_CONFIG, DS_DAPO_PROC

    out = {}
    ds = load_dataset(DS_DAPO_PROC, DAPO_PROC_CONFIG, split="train")
    out["dapo_rl"] = [(i, (r or "").strip()) for i, r in enumerate(ds["prompt"])]

    ds = load_dataset(DS_OPENR1_MATH, split="train")
    rows = []
    for i, p in enumerate(ds["prompt"]):
        user = next((m["content"] for m in p if m["role"] == "user"), "")
        rows.append((i, (user or "").strip()))
        if limit and len(rows) >= limit:
            break
    out["openr1_sft"] = rows
    return out


def build_index(rows):
    """Map each token -> row ids containing it, keeping only reasonably rare tokens so
    candidate generation stays cheap. Common words ("the", "find") are useless here."""
    tok_rows = [(i, toks(t)) for i, t in rows]
    df = defaultdict(int)
    for _, ts in tok_rows:
        for t in ts:
            df[t] += 1
    n = len(tok_rows)
    rare_cut = max(2, int(0.01 * n))  # token appears in <1% of rows
    inv = defaultdict(list)
    for i, ts in tok_rows:
        for t in ts:
            if df[t] <= rare_cut:
                inv[t].append(i)
    return {i: ts for i, ts in tok_rows}, inv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jaccard", type=float, default=0.8,
                    help="near-duplicate threshold on token Jaccard")
    ap.add_argument("--limit-train", type=int, default=None)
    args = ap.parse_args()
    _force_anonymous_hf()

    print("loading training corpora ...")
    train = load_training_texts(args.limit_train)
    indexed = {}
    for name, rows in train.items():
        print(f"  {name}: {len(rows):,} rows -> indexing")
        indexed[name] = (dict(rows), *build_index(rows))

    report = {"jaccard_threshold": args.jaccard, "benchmarks": {}}
    # normalized DAPO problem -> why it is blocked. Decontaminating the TRAINING side
    # keeps all five benchmarks intact and at full size.
    blocked: dict[str, dict] = {}
    for label, hf_id, cfg, split, field in BENCHMARKS:
        ds = load_dataset(hf_id, cfg, split=split)
        probs = [(r or "").strip() for r in ds[field]]
        entry = {"dataset": hf_id, "split": split, "n": len(probs), "against": {}}

        for corpus, (texts, tokmap, inv) in indexed.items():
            exact_map = defaultdict(list)
            for i, t in texts.items():
                exact_map[norm(t)].append(i)

            # The blocklist must catch EVERY colliding training row, not the best one
            # per benchmark problem -- a benchmark problem that appears twice in DAPO
            # would otherwise leave one copy behind. So the corpus we actually
            # decontaminate (dapo_rl) is scanned exhaustively; the report-only corpus
            # uses the rare-token index for speed.
            exhaustive = corpus == "dapo_rl"
            exact_hits, near_hits = [], []
            for bi, p in enumerate(probs):
                np_ = norm(p)
                if np_ in exact_map:
                    exact_hits.append({"bench_idx": bi, "train_idx": exact_map[np_],
                                       "problem": p[:160]})
                    # NB: do NOT `continue` here. A benchmark problem can have an
                    # exact duplicate AND separate near-duplicates in the corpus;
                    # short-circuiting left those near copies un-blocked.
                pt = toks(p)
                if exhaustive:
                    cand_ids = tokmap.keys()
                else:
                    counts = defaultdict(int)
                    for t in pt:
                        for j in inv.get(t, ()):
                            counts[j] += 1
                    cand_ids = [j for j, shared in counts.items() if shared >= 3]
                matches = []
                for j in cand_ids:
                    s = jaccard(pt, tokmap[j])
                    if s >= args.jaccard:
                        matches.append((s, j))
                if matches:
                    matches.sort(reverse=True)
                    near_hits.append({"bench_idx": bi,
                                      "train_idx": [j for _, j in matches],
                                      "jaccard": round(matches[0][0], 3),
                                      "n_matches": len(matches),
                                      "problem": p[:160],
                                      "train_problem": texts[matches[0][1]][:160]})

            if corpus == "dapo_rl":
                for how, hits in (("exact", exact_hits), ("near", near_hits)):
                    for h in hits:
                        for j in h["train_idx"]:
                            blocked[norm(texts[j])] = {
                                "benchmark": label, "how": how, "train_idx": j,
                                "jaccard": h.get("jaccard"),
                                "train_problem": texts[j][:200]}

            n = len(probs)
            # Count DISTINCT contaminated benchmark problems: one problem can appear
            # in both lists (an exact copy plus reformatted near copies).
            tot = len({h["bench_idx"] for h in exact_hits}
                      | {h["bench_idx"] for h in near_hits})
            entry["against"][corpus] = {
                "exact": len(exact_hits),
                "near": len(near_hits),
                "total": tot,
                "pct": round(100.0 * tot / max(1, n), 2),
                "exact_hits": exact_hits[:50],
                "near_hits": near_hits[:50],
            }
            print(f"{label:9s} vs {corpus:11s}: exact {len(exact_hits):3d}  "
                  f"near {len(near_hits):3d}  = {100.0*tot/max(1,n):5.2f}% of {n}")
        report["benchmarks"][label] = entry

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWROTE {OUT}")

    path = os.path.abspath(BLOCKLIST)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({
            "note": ("Normalized DAPO-Math-17k-Processed problems that collide with a "
                     "held-out benchmark. rl/data.py::load_dapo_processed drops these "
                     "so the benchmarks stay genuinely held out. Both sides normalize "
                     "via sft2rl.text_norm.norm_problem."),
            "jaccard_threshold": args.jaccard,
            "n": len(blocked),
            "blocked": blocked,
        }, f, indent=2)
    by_bench = defaultdict(int)
    for v in blocked.values():
        by_bench[v["benchmark"]] += 1
    print(f"WROTE {path}: {len(blocked)} DAPO rows to drop {dict(by_bench)}")


if __name__ == "__main__":
    main()
