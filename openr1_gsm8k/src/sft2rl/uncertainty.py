"""Uncertainty / entropy metrics over the pass@k probe samples.  [SKELETON]

WHOSE FILE THIS IS. The loading, joining and k-subsampling below are implemented and
tested; the metric functions are deliberately `NotImplementedError` for the
uncertainty work to fill in. Nothing here is imported by the existing pipeline, so
editing it cannot disturb a running sweep.

--------------------------------------------------------------------------------
WHAT DATA EXISTS, AND WHY IT IS NOT LOGITS
--------------------------------------------------------------------------------
Raw logits are not storable at this scale. One dose is 100 prompts x 100 samples x
~6,000 tokens, and the vocabulary is 151,936:

    full logits (bf16)      ~18.2 PB per dose      <- not an option
    top-20 logprobs          ~9.6 GB per dose
    top-5  logprobs          ~2.4 GB per dose
    sampled-token logprob    ~240 MB per dose

So the side-channel stores TOP-K LOGPROBS, width set by
`probe_learnability.py --logprobs_topk`. Everything here is written against that.

Consequences to design around:
  * Any entropy computed from a top-k table is a LOWER BOUND on the true entropy.
    The uncaptured tail mass  1 - sum_j exp(topk_logprobs[i][j])  bounds the error;
    `tail_mass()` returns it and every entropy function should report it alongside
    the estimate rather than quietly dropping it.
  * Sampling is temperature 1.0 / top_p 1.0, so these ARE the model's true logprobs
    -- no truncation or rescaling to undo. This is what makes the probe a proxy for
    the GRPO rollout distribution, and it is why the sampling params must not be
    changed for an uncertainty run.
  * A missing position is `None`, never 0.0. A logprob of 0.0 means probability 1.

--------------------------------------------------------------------------------
GETTING THE DATA
--------------------------------------------------------------------------------
All six doses (p00 + bs128head-p{20..100}) are already generated at n=100 and
published under DEFAULT_UNC_DIR (the maplecg NFS share) -- start with

    for ps in load_prompt_samples(dump_path("p60")):
        ...

Regenerating from scratch (needs a GPU box; see scripts/run_openr1_unc.sh):

    python scripts/probe_learnability.py \
        $ROOT/merged/openr1-bs128head-p100 \
        $ROOT/eval/openr1/unc/bs128head-p100.json \
        --n 100 --tp 1 --scorer math --source math_dapo_proc \
        --val_dir $ROOT/rl_data-openr1/passk_probe \
        --max_tokens 8192 --max_prompt_tokens 768 --max_model_len 9216 \
        --logprobs_topk 20 --save_text_per_prompt 100

  * `--save_text_per_prompt 100` matters: the default keeps text for only 2 samples
    per prompt, and any answer-clustering metric needs all of them.
  * Write to a SEPARATE out_json directory (`eval/openr1/unc/`, not `passk/`). The
    summary JSON is the sweep's resume sentinel -- landing one in `passk/` would make
    the chain skip that dose forever.
  * Cost is a full re-generation, ~3.2 GPU-h per dose at n=100. `--n 32` is ~1 h and
    is usually enough to develop against; the k-curve just stops at k=32.
  * These are NOT the same samples as the existing pass@k run (no seed is set), so
    compare against the summary JSON this run writes, not the old one. That file
    recomputes pass@k etc. on exactly the samples the logprobs describe.

--------------------------------------------------------------------------------
CONVENTIONS
--------------------------------------------------------------------------------
Natural log throughout (logprobs come from vLLM in nats). Return entropies in nats
and say so in the metric name or docstring if you switch.

`group_metrics` in passk_math.py is the model to follow for k-resolved reporting:
exact closed forms over the drawn samples where one exists, and honest labelling of
the estimator where it does not.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

__all__ = [
    "Sample", "PromptSamples", "DEFAULT_UNC_DIR", "dump_path",
    "load_prompt_samples", "load_embeddings", "subsample", "tail_mass", "k_curve_from",
    "STUDY_E_MATRIX", "spearman", "load_matrix", "matrix_row",
    "add_metric_rows", "compare_rows",
    "mean_token_entropy", "sequence_nll", "predictive_entropy",
    "umpire", "fit_umpire_alpha", "semantic_entropy",
    "epistemic_aleatoric_split", "uncertainty_at_k", "uncertainty_curve",
]


# --------------------------------------------------------------------------- data

# Where the finished dumps live. The default assumes the maplecg NFS share is
# mounted NEXT TO the repo checkout (~/maplecg_nfs_public beside
# ~/sft2rl-transition-signal), which is the lab-box layout. Anchored to this file,
# not the CWD, so it resolves from anywhere; override with SFT2RL_UNC_DIR if your
# layout differs.
DEFAULT_UNC_DIR = Path(os.environ.get("SFT2RL_UNC_DIR")
                       or Path(__file__).resolve().parents[4]
                       / "maplecg_nfs_public/alfred/sft2rl-transition-signal/unc")


def dump_path(dose: str, arm: str = "bs128head", n: int = 100,
              data_dir: str | os.PathLike | None = None) -> str:
    """Completions-dump path for one dose, e.g. `dump_path("p60")`.

    p00 is the shared pre-SFT policy, so its files are arm-less (`p00-n100.json.*`);
    every other dose is `<arm>-<dose>-n<n>.json.*`. Raises FileNotFoundError with
    the resolved path so a missing NFS mount fails loudly instead of yielding an
    empty iterator downstream.
    """
    base = f"p00-n{n}.json" if dose == "p00" else f"{arm}-{dose}-n{n}.json"
    p = Path(data_dir if data_dir is not None else DEFAULT_UNC_DIR) \
        / f"{base}.completions.jsonl.gz"
    if not p.exists():
        raise FileNotFoundError(
            f"no dump at {p} -- is the NFS share mounted? "
            f"(set SFT2RL_UNC_DIR or pass data_dir= to point elsewhere)")
    return str(p)


@dataclass
class Sample:
    """One completion for one prompt.

    text/answer are present only if the run kept text for this sample index
    (`--save_text_per_prompt`); token-level fields only if `--save_logprobs`.

    `embedding` is the side-channel `umpire` consumes. The probe cannot produce it (vLLM
    serves generation, not pooling), so `scripts/embed_completions.py` writes it in a
    second pass and `load_prompt_samples` joins it by name. None = never embedded and
    `umpire` raises; [] = the pass ran and had nothing to embed, and `umpire` skips it.
    """
    prompt_idx: int
    sample_idx: int
    finish_reason: str            # 'stop' = EOS emitted; 'length' = hit the cap
    n_tokens: int
    score: float                  # the same >=0.999-is-correct reward pass@k uses
    text: str | None = None
    answer: str | None = None     # gold answer for the PROMPT, not the sample's
    token_ids: list[int] | None = None
    sampled_logprob: list[float | None] | None = None
    topk_ids: list[list[int]] | None = None
    topk_logprobs: list[list[float]] | None = None
    # A run with --logprobs_store entropy reduces each position's top-k table to these
    # two floats at generation time and writes no table at all (~40x smaller at k=20).
    # token_entropy is the TRUNCATED top-k entropy in nats, token_tail_mass the mass the
    # table missed; the renormalised variant is H/(1-t) + log(1-t). A position vLLM
    # omitted is None in both, never 0.0.
    token_entropy: list[float | None] | None = None
    token_tail_mass: list[float | None] | None = None
    embedding: list[float] | None = None   # None = never embedded; [] = nothing to embed

    @property
    def correct(self) -> bool:
        return self.score >= 0.999

    @property
    def terminated(self) -> bool:
        return self.finish_reason == "stop"

    @property
    def has_logprobs(self) -> bool:
        return self.sampled_logprob is not None

    @property
    def has_topk(self) -> bool:
        return bool(self.topk_logprobs)

    @property
    def has_token_entropy(self) -> bool:
        """Per-token entropy is available -- precomputed, or derivable from a table."""
        return bool(self.token_entropy) or bool(self.topk_logprobs)

    @property
    def has_embedding(self) -> bool:
        return bool(self.embedding)


@dataclass
class PromptSamples:
    """All samples drawn for one prompt, plus the run-level metadata."""
    prompt_idx: int
    samples: list[Sample] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def n_correct(self) -> int:
        return sum(s.correct for s in self.samples)

    @property
    def scores(self) -> list[float]:
        return [s.score for s in self.samples]


def load_prompt_samples(completions_path: str,
                        logprobs_path: str | None = None,
                        max_prompts: int | None = None,
                        embeddings_path: str | None = None,
                        embedding_variant: str = "full") -> Iterator[PromptSamples]:
    """Stream (prompt -> its samples), joining the completions and logprobs dumps.

    Yields prompts in ascending prompt_idx. Streaming rather than returning a list
    because a top-20 logprobs dump is ~10 GB per dose and will not fit in memory.

    `completions_path` may be a bare filename (`"p00-n100.json.completions.jsonl.gz"`)
    or just a dose via `dump_path` -- bare relative names that don't exist locally are
    resolved against DEFAULT_UNC_DIR, so the collaborator never types the NFS path.

    `logprobs_path` defaults to the completions path with `.completions.` swapped for
    `.logprobs.`; pass it explicitly if the run wrote elsewhere. Missing logprobs is
    not an error -- the Sample token fields stay None -- so text-only metrics still
    work against the dumps the existing sweep already produced.

    `embeddings_path` defaults to `.completions.` swapped for `.embeddings.` with a
    `.npz` extension, i.e. whatever `scripts/embed_completions.py` wrote. Also optional.
    `embedding_variant` picks which of that file's variants lands in `Sample.embedding`
    ("full", "final", "full_with_prompt", "final_with_prompt"); see the script for why
    the prompt-free ones are the ones with dynamic range. A sample present in the file
    but with nothing embeddable gets `[]`, a sample absent from it keeps `None`, which is
    exactly the distinction `umpire` skips vs raises on.

    NOTE both files are grouped by prompt_idx in ascending order (probe_learnability
    writes them in a nested loop), which is what lets this join by streaming both in
    lockstep instead of building an index.
    """
    if not os.path.exists(completions_path) and not os.path.isabs(completions_path):
        cand = str(DEFAULT_UNC_DIR / completions_path)
        if os.path.exists(cand):
            completions_path = cand
    if logprobs_path is None:
        cand = completions_path.replace(".completions.", ".logprobs.")
        logprobs_path = cand if cand != completions_path and os.path.exists(cand) else None
    if embeddings_path is None:
        cand = completions_path.replace(".completions.jsonl.gz", ".embeddings.npz")
        embeddings_path = cand if cand != completions_path and os.path.exists(cand) else None
    emb = (load_embeddings(embeddings_path, embedding_variant)
           if embeddings_path else None)

    lp_iter = _iter_jsonl(logprobs_path) if logprobs_path else iter(())
    lp_next = next(lp_iter, None)

    meta: dict = {}
    cur: PromptSamples | None = None
    n_done = 0
    for rec in _iter_jsonl(completions_path):
        if "_meta" in rec:
            meta = rec["_meta"]
            continue
        pi = rec["prompt_idx"]
        if cur is not None and pi != cur.prompt_idx:
            yield cur
            n_done += 1
            if max_prompts is not None and n_done >= max_prompts:
                return
            cur = None
        if cur is None:
            cur = PromptSamples(prompt_idx=pi, meta=meta)

        s = Sample(prompt_idx=pi, sample_idx=rec["sample_idx"],
                   finish_reason=rec.get("finish_reason", "?"),
                   n_tokens=rec.get("n_tokens", 0), score=rec.get("score", 0.0),
                   text=rec.get("text"), answer=rec.get("answer"),
                   embedding=rec.get("embedding"))
        if emb is not None and s.embedding is None:
            s.embedding = emb.get((s.prompt_idx, s.sample_idx))

        # Advance the logprobs stream to this (prompt, sample), skipping any it lacks.
        while lp_next is not None and "_meta" in lp_next:
            lp_next = next(lp_iter, None)
        while (lp_next is not None
               and (lp_next["prompt_idx"], lp_next["sample_idx"])
               < (s.prompt_idx, s.sample_idx)):
            lp_next = next(lp_iter, None)
        if (lp_next is not None
                and (lp_next["prompt_idx"], lp_next["sample_idx"])
                == (s.prompt_idx, s.sample_idx)):
            s.token_ids = lp_next.get("token_ids")
            s.sampled_logprob = lp_next.get("sampled_logprob")
            s.topk_ids = lp_next.get("topk_ids")
            s.topk_logprobs = lp_next.get("topk_logprobs")
            s.token_entropy = lp_next.get("token_entropy")
            s.token_tail_mass = lp_next.get("token_tail_mass")
            lp_next = next(lp_iter, None)

        cur.samples.append(s)
    if cur is not None:
        yield cur


def load_embeddings(path: str, variant: str = "full") -> dict[tuple[int, int], list[float]]:
    """{(prompt_idx, sample_idx) -> vector} from a `scripts/embed_completions.py` npz.

    One variant is loaded, not all four, because npz members are read lazily and a dose
    is ~50 MB per variant at 2,560 dims. A row whose `has_<variant>` flag is False comes
    back as `[]` -- the pass ran and had nothing to embed (no extractable final answer,
    no recoverable text) -- which is what makes `umpire` skip it instead of raising.

    Raises on an unknown variant, listing what the file actually has, because a typo
    would otherwise look like "no embeddings" and take the metric down with it.
    """
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        if variant not in z.files:
            have = [f for f in z.files
                    if f not in ("prompt_idx", "sample_idx", "meta")
                    and not f.startswith("has_")]
            raise ValueError(
                f"{path} has no '{variant}' embeddings; it carries {have}")
        vectors = z[variant]
        present = z[f"has_{variant}"]
        prompt_idx = z["prompt_idx"]
        sample_idx = z["sample_idx"]

    out: dict[tuple[int, int], list[float]] = {}
    for i in range(len(prompt_idx)):
        key = (int(prompt_idx[i]), int(sample_idx[i]))
        out[key] = vectors[i].astype("float64").tolist() if present[i] else []
    return out


def _iter_jsonl(path: str) -> Iterator[dict]:
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def subsample(ps: PromptSamples, k: int, seed: int = 0,
              replicate: int = 0) -> list[Sample]:
    """A deterministic k-subset of one prompt's samples, WITHOUT replacement.

    This is the Monte-Carlo counterpart of what passk_math.group_metrics does in
    closed form. Prefer a closed form when your metric admits one -- resampling adds
    variance to a quantity you may be able to write down. Use this when it does not
    (semantic clustering, for instance, has no hypergeometric shortcut).

    Deterministic in (prompt_idx, k, seed, replicate) so a metric is reproducible and
    so replicate=0..R-1 gives independent draws for an error bar.
    """
    if k > len(ps.samples):
        raise ValueError(f"k={k} > {len(ps.samples)} samples for prompt {ps.prompt_idx}")
    rng = random.Random((ps.prompt_idx, k, seed, replicate).__hash__())
    return rng.sample(ps.samples, k)


def k_curve_from(n: int, ks: list[int] | None = None) -> list[int]:
    """Powers of two up to n, n always included -- same ladder as passk_math."""
    from .passk_math import k_curve
    return k_curve(ks, n)


def tail_mass(topk_logprobs: list[float]) -> float:
    """Probability mass NOT captured by one position's top-k table.

    1 - sum_j exp(lp_j), clamped to [0, 1]. This is the honest error bar on any
    entropy computed from a truncated distribution: report it next to the estimate.
    A value near 0 means the top-k covers the distribution and the entropy estimate
    is tight; near 1 means the model is diffuse and top-k tells you very little.
    """
    if not topk_logprobs:
        return 1.0
    m = 1.0 - sum(math.exp(lp) for lp in topk_logprobs)
    return min(1.0, max(0.0, m))


# ------------------------------------------------------------- Study E results table
#
# results_updated/full_post_sft_metrics.csv is the Study E "full matrix" (every pre-RL and
# post-RL metric x the six checkpoints), generated by scripts/make_study_e_matrix.py
# from the results artifact. The helpers below let uncertainty metrics join that
# table and be compared against the metrics already in it, using the same
# rho-vs-benchmark convention (Spearman against the sample-weighted mean of the five
# held-out benchmarks after RL -- the row named in MATRIX_RHO_TARGET).

STUDY_E_MATRIX = Path(__file__).resolve().parents[2] / "results_updated/full_post_sft_metrics.csv"
MATRIX_DOSES = ("p00", "p20", "p40", "p60", "p80", "p100")
MATRIX_RHO_TARGET = "5-benchmark weighted mean (w = problem counts; the ρ target)"


def spearman(values, target) -> float | None:
    """Tie-aware Spearman rank correlation, skipping non-numeric pairs.

    Same algorithm as the artifact's matrix (average ranks for ties; a pair is
    dropped if values[i] does not parse as a float, e.g. '—' cells; None if fewer
    than 3 pairs survive or either side is constant). Sign follows the row's native
    direction -- lower-is-better rows come out negative when they track the target.
    """
    pairs = []
    for v, t in zip(values, target):
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        pairs.append((x, float(t)))
    if len(pairs) < 3:
        return None

    def rank(a):
        order = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and a[order[j + 1]] == a[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r

    ra = rank([p[0] for p in pairs]); rb = rank([p[1] for p in pairs])
    n = len(ra); m = (n + 1) / 2
    num = sum((a - m) * (b - m) for a, b in zip(ra, rb))
    da = sum((a - m) ** 2 for a in ra); db = sum((b - m) ** 2 for b in rb)
    return num / math.sqrt(da * db) if da and db else None


def load_matrix(csv_path: str | os.PathLike | None = None) -> list[dict]:
    """The Study E matrix as a list of row dicts (section, metric, p00..p100, rho).

    Raises FileNotFoundError if the CSV is absent -- run
    scripts/make_study_e_matrix.py (or ask Alfred for the file) first.
    """
    path = Path(csv_path if csv_path is not None else STUDY_E_MATRIX)
    if not path.exists():
        raise FileNotFoundError(
            f"no matrix at {path} -- generate it with scripts/make_study_e_matrix.py")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def matrix_row(metric: str, csv_path: str | os.PathLike | None = None) -> list[float | None]:
    """One metric's six per-dose values, parsed ('—' -> None). Raises KeyError."""
    for r in load_matrix(csv_path):
        if r["metric"] == metric:
            out = []
            for d in MATRIX_DOSES:
                try:
                    out.append(float(r[d]))
                except (TypeError, ValueError):
                    out.append(None)
            return out
    raise KeyError(f"no row named {metric!r} in the Study E matrix")


def add_metric_rows(rows: dict[str, list], section: str,
                    csv_path: str | os.PathLike | None = None) -> None:
    """Add (or replace) metric rows in the Study E matrix CSV.

    rows maps a metric name -> its six per-dose values ordered p00..p100; a value
    may be None (written as '—', e.g. p00 for an SFT-only quantity). Each row gets
    the same rho-vs-benchmark column as the existing table, computed against the
    MATRIX_RHO_TARGET row already in the CSV. A metric name that already exists is
    replaced in place (so re-running an analysis is idempotent); new names are
    appended at the end of `section`, creating the section if needed.

    Name rows to match the table's conventions, e.g. "predictive_entropy@8" for a
    group-size-8 metric, and use a section like
    "Uncertainty side-channel — predictive entropy (nats, top-20 lower bound)".
    """
    if not rows:
        raise ValueError("rows is empty")
    for name, vals in rows.items():
        if len(vals) != len(MATRIX_DOSES):
            raise ValueError(f"{name!r}: expected {len(MATRIX_DOSES)} values "
                             f"(doses {MATRIX_DOSES}), got {len(vals)}")
    path = Path(csv_path if csv_path is not None else STUDY_E_MATRIX)
    existing = load_matrix(path)
    target = None
    for r in existing:
        if r["metric"] == MATRIX_RHO_TARGET:
            target = [float(r[d]) for d in MATRIX_DOSES]
    if target is None:
        raise ValueError(f"matrix at {path} has no {MATRIX_RHO_TARGET!r} row -- "
                         "cannot compute the rho column")

    def render(name, vals):
        cells = ["—" if v is None else v if isinstance(v, str) else f"{float(v):.3f}"
                 for v in vals]
        s = spearman(cells, target)
        rho = "—" if s is None else f"{s:+.2f}"
        return {"section": section, "metric": name,
                **dict(zip(MATRIX_DOSES, cells)), "rho_vs_bench": rho}

    new = {name: render(name, vals) for name, vals in rows.items()}
    out, last_in_section = [], -1
    for r in existing:
        if r["metric"] in new:                    # replace in place, keep position
            r = {**new.pop(r["metric"]), "section": r["section"]}
        out.append(r)
        if r["section"] == section:
            last_in_section = len(out) - 1
    rest = list(new.values())
    if rest:
        at = last_in_section + 1 if last_in_section >= 0 else len(out)
        out[at:at] = rest
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["section", "metric", *MATRIX_DOSES, "rho_vs_bench"])
        w.writeheader()
        w.writerows(out)


def compare_rows(metric_a: str, metric_b: str,
                 csv_path: str | os.PathLike | None = None) -> dict:
    """Spearman between two matrix rows across the dose axis, with diagnostics.

    The cheap first question for any new uncertainty metric: does it carry
    information the existing probe metrics don't? E.g.
    compare_rows("predictive_entropy@8", "signal@8"). |rho| near 1 on the six
    doses means the new metric rank-duplicates an old one; remember n=6 (n=5 for
    rows with a '—' at p00), so treat these as descriptive, not inferential.
    """
    a = matrix_row(metric_a, csv_path); b = matrix_row(metric_b, csv_path)
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    return {"spearman": spearman([p[0] for p in pairs], [p[1] for p in pairs]),
            "n_pairs": len(pairs), "doses": MATRIX_DOSES,
            metric_a: a, metric_b: b}


# ------------------------------------------------------------------- metrics (TODO)
#
# Each returns a dict so an estimate can travel with its own diagnostics (tail mass,
# how many samples/positions were usable, which estimator was applied). Aggregators
# below expect that shape. Raise on unusable input rather than returning a plausible
# number -- a silently-wrong entropy is indistinguishable from a real result.


def mean_token_entropy(sample: Sample, length_normalise: bool = True,
                       renormalise: bool = False) -> dict:
    """Shannon entropy of the next-token distribution, averaged over ONE completion's
    steps (nats).

        H_i  = -sum_j p_ij log p_ij   over the top-k table at step i
        mean = (1/T) sum_i H_i, or sum_i H_i when length_normalise=False

    Unlike `sequence_nll`, which sees only the sampled token's logprob, this reads
    the whole predictive distribution at each step.

    Two sources, same number. A run with `--logprobs_store topk` carries the raw
    tables and H_i is computed here; a run with `--logprobs_store entropy` did that
    reduction at generation time and carries `token_entropy` + `token_tail_mass`
    instead, which is preferred when present (it is the same estimator, from the same
    tables, before they were discarded). `renormalise` works on either, because
    H_renorm = H/(1-t) + log(1-t) needs only the two stored floats.

    Args:
        sample: completion to score; needs `has_token_entropy`, else raises.
        length_normalise: average over steps instead of summing. Keep True -- lengths
            run 1..8192, so the sum mostly measures length.
        renormalise: rescale each step's top-k to sum to 1, giving
            H(token | token in top-k). Off by default: the truncated sum is a strict
            lower bound on the true step entropy (with `tail_mass_mean` the missing
            mass), while the renormalised one bounds it in neither direction -- use it
            only as a sensitivity check.

    Returns {"mean": float | None (None if no step was scorable), "n_positions": int,
    "n_missing": int, "tail_mass_mean": float | None, "length_normalise": bool,
    "estimator": str}.

    Per-completion by design: score each sample once, then average the per-sample
    values at the group/k layer (`n_positions` is there to weight by tokens instead).
    """
    if not sample.has_token_entropy:
        raise ValueError(
            f"sample {sample.sample_idx} of prompt {sample.prompt_idx} carries neither "
            f"top-k logprobs nor precomputed token_entropy; cannot compute "
            f"mean_token_entropy")

    if sample.token_entropy is not None:
        # Precomputed at generation time. tail is required alongside it: without the
        # captured mass there is no renormalised variant and no error bar.
        tails = sample.token_tail_mass
        if tails is None:
            raise ValueError(
                f"sample {sample.sample_idx} of prompt {sample.prompt_idx} has "
                f"token_entropy but no token_tail_mass; the estimate would have no "
                f"error bar and renormalise= could not be honoured")
        steps = ((h, t) for h, t in zip(sample.token_entropy, tails))
    else:
        def _from_tables():
            for row in sample.topk_logprobs:
                if not row:
                    yield None, None
                    continue
                p = [math.exp(lp) for lp in row]
                yield (-sum(px * lp for px, lp in zip(p, row)),
                       min(1.0, max(0.0, 1.0 - sum(p))))
        steps = _from_tables()

    h_sum = 0.0
    tail_sum = 0.0
    n_steps = 0
    n_missing = 0
    for h, t in steps:
        if h is None or t is None:
            n_missing += 1          # vLLM omitted this step; skipping beats scoring 0.0
            continue
        if renormalise:
            z = 1.0 - t
            h = h / z + math.log(z) if z > 0.0 else 0.0   # entropy of q_j = p_j / z
        h_sum += h
        tail_sum += t
        n_steps += 1

    mean = None if n_steps == 0 else (h_sum / n_steps if length_normalise else h_sum)
    return {"mean": mean,
            "n_positions": n_steps,
            "n_missing": n_missing,
            "tail_mass_mean": tail_sum / n_steps if n_steps else None,
            "length_normalise": length_normalise,
            "estimator": "topk-renormalised" if renormalise else "topk-truncated"}


def sequence_nll(sample: Sample, length_normalise: bool = True) -> dict:
    """Surprisal of ONE sampled sequence: -log p(y|x), optionally per token.

    Uses `sampled_logprob` only, so it works without a top-k table. Without length
    normalisation this is dominated by length -- and length varies 1..8192 across
    these samples -- so `length_normalise=True` is almost certainly what you want.

    `nll` follows `length_normalise`: it is the mean NLL over scored tokens when
    True and the summed sequence NLL when False. `nll_per_token` is always the mean,
    which keeps the result directly comparable to the probe's `first_gen_nll`.

    Returns:
        {"nll": float | None, "nll_per_token": float | None,
         "n_tokens": int, "n_missing": int, "length_normalise": bool}

    This is the single-sample version of what the probe already reports as
    `first_gen_nll` (see probe_learnability._first_gen_nll). Match its convention --
    mean over positions that actually carried a logprob, None rather than 0.0 when
    none did -- so the two are comparable. `n_tokens` counts positions that carried
    a logprob, not the completion's nominal length; omitted positions are reported
    separately as `n_missing`.
    """
    if sample.sampled_logprob is None:
        raise ValueError(
            f"sample {sample.sample_idx} of prompt {sample.prompt_idx} has no sampled "
            f"token logprobs; cannot compute sequence_nll")

    total_nll = 0.0
    n_tokens = 0
    n_missing = 0
    for position, lp in enumerate(sample.sampled_logprob):
        if lp is None:
            n_missing += 1
            continue
        if not math.isfinite(lp) or lp > 0.0:
            raise ValueError(
                f"sample {sample.sample_idx} of prompt {sample.prompt_idx} has invalid "
                f"logprob {lp!r} at position {position}")
        total_nll -= lp
        n_tokens += 1

    if n_tokens == 0:
        nll_per_token = None
        nll = None
    else:
        nll_per_token = total_nll / n_tokens
        nll = nll_per_token if length_normalise else total_nll
    return {"nll": nll,
            "nll_per_token": nll_per_token,
            "n_tokens": n_tokens,
            "n_missing": n_missing,
            "length_normalise": length_normalise}


def predictive_entropy(samples: list[Sample], length_normalise: bool = True) -> dict:
    """Monte-Carlo predictive entropy over a GROUP of samples for one prompt.

        y_k ~ p(. | x)
        H(Y | x) = E[-log p(Y | x)] ~= -(1/K) sum_k log p(y_k | x)

    The samples are drawn from p, so their sampling frequency already supplies the
    probability weighting in -sum_y p(y|x) log p(y|x); multiplying each NLL by its
    sequence probability again would estimate a different quantity.

    With `length_normalise=False`, this is the standard sequence-level Monte-Carlo
    entropy estimator. With the default True, each sequence contributes its mean
    token NLL instead. That is a useful length-normalised uncertainty proxy, but not
    literal entropy over complete sequences. It weights completions equally rather
    than pooling their tokens, so long completions do not dominate the result.

    A sample whose logprob record exists but has no scorable positions is skipped and
    counted in `n_missing`; a sample with no logprob record raises via `sequence_nll`,
    because silently dropping a missing sidecar could bias the group estimate.

    Returns:
        {"entropy": float | None,       # None if no sample was scorable
         "n_samples": int,             # scorable samples
         "n_missing": int,             # samples with no scorable positions
         "n_tokens": int,              # total scored token positions
         "n_missing_tokens": int,      # omitted token positions
         "per_sample": list[float],
         "length_normalise": bool}
    """
    if not samples:
        raise ValueError("samples is empty; cannot compute predictive_entropy")

    per_sample: list[float] = []
    n_missing = 0
    n_tokens = 0
    n_missing_tokens = 0
    for sample in samples:
        result = sequence_nll(sample, length_normalise=length_normalise)
        n_tokens += result["n_tokens"]
        n_missing_tokens += result["n_missing"]
        if result["nll"] is None:
            n_missing += 1
            continue
        per_sample.append(result["nll"])

    entropy = sum(per_sample) / len(per_sample) if per_sample else None
    return {"entropy": entropy,
            "n_samples": len(per_sample),
            "n_missing": n_missing,
            "n_tokens": n_tokens,
            "n_missing_tokens": n_missing_tokens,
            "per_sample": per_sample,
            "length_normalise": length_normalise}


def umpire(samples: list[Sample], alpha: float = 1.0, jitter: float = 1e-8,
           length_normalise: bool = True) -> dict:
    """UMPIRE: embedding-diversity (log-det) + incoherence (quadratic entropy).

        logdet_term = 1/(2k) * log det(E E^T + jitter I)      E = unit-norm embeddings
        quad_term   = 1/k * sum_i (1 - p_i)
        UMPIRE      = logdet_term + alpha * quad_term

    The log-det term is a VOLUME: k identical generations make E E^T rank one and drive
    it to a floor, k orthogonal ones give E E^T = I and a term of ~0. It is the only
    metric here that reads what the samples SAY rather than how confident the model was.

    MEASURED: on p60 at k=16 over 100 prompts the log-det term scored rho = -0.04 against
    per-prompt pass rate, against -0.42 for predictive_entropy, and the full UMPIRE scored
    -0.24 -- WORSE than its own quadratic term alone (-0.44), because at alpha=1 the
    log-det is ~6x larger in scale and dominates the sum. Treat the composite with
    suspicion on this data.

    Two numerical facts to design reporting around:
      * `jitter` is not a numerical nicety, it sets the log-det floor and hence the
        term's dynamic range: identical embeddings at k=8 give 1/16 * (log 8 + 7 log
        jitter) = -7.93 at jitter=1e-8 but -5.4 at 1e-6, and the floor also moves with
        k (-9.1 at k=100). Near-degenerate Gram matrices are the NORM on math -- many
        samples share a chain -- so this is a live effect, not a corner case. Treat
        jitter as a declared resolution floor and keep it fixed across doses and k; a
        comparison between two jitters, or across k, is not a comparison. When
        `sklearn.fast_logdet` reports a non-positive sign (a numerically non-PSD
        jittered kernel) it returns -inf; that is clamped to the lowest log det k unit
        vectors admit, log(k + jitter) + (k-1) log jitter, i.e. total collapse.
      * `length_normalise` decides what p_i is, and the two choices are not equally
        usable here. With False, p_i = exp(sum log p) and the term is the Monte-Carlo
        estimator of the Gini-Simpson index 1 - sum_y p(y)^2 -- but that probability
        underflows to 0.0 past ~745 nats, so on these completion lengths the term is
        pinned at 1.0 for essentially every prompt: constant, not merely noisy. With
        True (the default) p_i = exp(mean token logprob), the geometric mean token
        probability, which is well scaled here but is a confidence proxy rather than
        Gini-Simpson. `length_normalise` is echoed back so a stored row says which.

    Embeddings come from the `Sample.embedding` placeholder, which no dump populates
    yet. The None-vs-empty convention mirrors the logprob one: `None` means the sample
    never went through the embedding pass and RAISES, `[]` means the pass ran and had
    nothing to embed (an unextractable answer, say) and is skipped and counted. Vectors
    are L2-normalised here, so an unnormalised embedding pass is fine.

    The two terms need not cover the same samples -- a sample can have an embedding but
    no logprobs -- so `n_embedded` and `n_scored` are reported separately and each term
    is normalised by its own count.

    Returns:
        {"umpire": float | None,
         "logdet_term": float | None,
         "quadratic_entropy": float | None,   # 1 - exp(sum log p), or of the mean
         #                                      log p when length_normalise
         "alpha": float, "jitter": float,
         "n_embedded": int, "n_missing_embedding": int,
         "n_scored": int, "n_missing_logprobs": int,
         "embedding_dim": int | None,
         "length_normalise": bool}
    """
    import numpy as np
    from sklearn.utils.extmath import fast_logdet

    if not samples:
        raise ValueError("samples is empty; cannot compute umpire")
    if jitter <= 0.0:
        raise ValueError(f"jitter must be positive (it is the log-det floor), got {jitter}")

    vectors: list[list[float]] = []
    n_missing_embedding = 0
    for sample in samples:
        if sample.embedding is None:
            raise ValueError(
                f"sample {sample.sample_idx} of prompt {sample.prompt_idx} has no "
                f"embedding; run the embedding pass first (set embedding=[] for a "
                f"sample it could not embed, so it is skipped rather than missing)")
        if not sample.embedding:
            n_missing_embedding += 1
            continue
        vectors.append(sample.embedding)

    dim = len(vectors[0]) if vectors else None
    if any(len(v) != dim for v in vectors):
        raise ValueError("embeddings have inconsistent dimensions across samples")

    if vectors:
        e = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(e, axis=1)
        if not np.all(norms > 0.0):
            raise ValueError("an embedding is the zero vector; cannot L2-normalise it")
        e = e / norms[:, None]
        k = e.shape[0]
        kernel = e @ e.T
        logdet = fast_logdet(kernel + np.identity(k) * jitter)
        # Clamp instead of letting fast_logdet's -inf (non-positive sign, i.e. a
        # numerically non-PSD kernel) into a mean over prompts. Rows are unit-norm so
        # trace(K) = k and log is concave, so the sum is minimised at lambda =
        # (k, 0, ..., 0): total collapse is the lowest value the geometry admits.
        logdet_floor = math.log(k + jitter) + (k - 1) * math.log(jitter)
        logdet_floored = not (logdet > logdet_floor)     # also catches -inf and nan
        if logdet_floored:
            logdet = logdet_floor
        logdet_term = float(logdet / (2 * k))
    else:
        logdet_term = None
        logdet_floored = False

    incoherence: list[float] = []
    n_missing_logprobs = 0
    for sample in samples:
        if sample.sampled_logprob is None:
            n_missing_logprobs += 1
            continue
        result = sequence_nll(sample, length_normalise=length_normalise)
        if result["nll"] is None:
            n_missing_logprobs += 1
            continue
        # exp() of a large negative underflows to 0.0 rather than raising: the term pins
        # at 1.0, which is the degeneracy the docstring warns about.
        incoherence.append(1.0 - math.exp(-result["nll"]))

    quad = np.mean(incoherence) if incoherence else None

    total = None if (logdet_term is None or quad is None) else logdet_term + alpha * quad
    return {"umpire": total,
            "logdet_term": logdet_term,
            "quadratic_entropy": quad,
            "alpha": alpha,
            "jitter": jitter,
            "n_embedded": len(vectors),
            "n_missing_embedding": n_missing_embedding,
            "n_scored": len(incoherence),
            "n_missing_logprobs": n_missing_logprobs,
            "embedding_dim": dim,
            "length_normalise": length_normalise}


def fit_umpire_alpha(rows: list[dict], dev_ratio: float = 0.1, seed: int = 10) -> dict:
    """Fit UMPIRE's alpha as |median(logdet_term) / median(quadratic_entropy)|.

    `rows` are per-prompt `umpire(...)` results for ONE dose. A random (not balanced)
    dev split is taken so the fit sees the dose's real prompt distribution, then alpha
    is the ratio of medians that puts the two terms on a common scale.

    CAVEAT, and it belongs in any write-up that uses this: fitting per dose gives each
    dose a different metric, so a UMPIRE curve along the dose axis partly tracks its own
    normaliser rather than the model. Fit once and freeze the value if you need doses to
    be comparable; `alpha` is threaded through `umpire` explicitly so either policy is
    a caller decision.

    Rows whose `logdet_term` or `quadratic_entropy` is None (nothing embedded, nothing
    scored) are dropped from the fit and counted.

    Returns {"alpha": float, "n_dev": int, "n_dropped": int,
             "median_logdet": float, "median_quadratic": float, "dev_ratio": float,
             "seed": int}.
    """
    import statistics

    if not rows:
        raise ValueError("rows is empty; cannot fit alpha")
    if not 0.0 < dev_ratio <= 1.0:
        raise ValueError(f"dev_ratio must be in (0, 1], got {dev_ratio}")

    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    n_dev = max(1, round(len(rows) * dev_ratio))
    dev = [rows[i] for i in order[:n_dev]]

    usable = [r for r in dev
              if r.get("logdet_term") is not None
              and r.get("quadratic_entropy") is not None]
    if not usable:
        raise ValueError(
            f"no usable row in the {n_dev}-prompt dev split; every one is missing a "
            f"logdet_term or a quadratic_entropy")

    median_logdet = statistics.median(r["logdet_term"] for r in usable)
    median_quad = statistics.median(r["quadratic_entropy"] for r in usable)
    if median_quad == 0.0:
        raise ValueError("median quadratic_entropy is 0; alpha would be undefined")

    return {"alpha": abs(median_logdet / median_quad),
            "n_dev": len(usable),
            "n_dropped": n_dev - len(usable),
            "median_logdet": median_logdet,
            "median_quadratic": median_quad,
            "dev_ratio": dev_ratio,
            "seed": seed}


def semantic_entropy(samples: list[Sample]) -> dict:
    """Semantic entropy (Kuhn et al. 2023): entropy over MEANING clusters, not strings.

    Cluster the samples by semantic equivalence, then take entropy of the aggregated
    cluster probabilities (summing member sequence probabilities, not counts, if you
    want the paper's version rather than the frequency approximation).

    On a math task, answer equivalence is the natural equivalence relation, so the
    interesting choice is whether you cluster on the ANSWER or on the REASONING. Two
    samples reaching 42 by different arguments are one semantic cluster by answer and
    two by reasoning. When clustering by answer, reuse the symbolic equality in
    rl/rewards/math_reward.py (math-verify) rather than writing a second notion of
    answer equality that can disagree with the reward.

    Returns {"entropy": float, "n_clusters": int, "cluster_sizes": list[int]}.
    """
    raise NotImplementedError("uncertainty work: implement semantic_entropy")


def epistemic_aleatoric_split(samples_by_policy: dict[str, list[Sample]]) -> dict:
    """Decompose total uncertainty into epistemic and aleatoric parts.

    Total = aleatoric (irreducible task noise) + epistemic (model's own ignorance).
    Standard estimator needs an ENSEMBLE; here the natural ensemble is the SFT dose
    axis, since p20..p100 are checkpoints of one run:

        aleatoric ~= E_policy[ H(Y | x, policy) ]
        epistemic ~= H( E_policy[ p(Y | x, policy) ] ) - aleatoric

    Args:
        samples_by_policy: {policy_label: samples for ONE prompt}, e.g. keyed by dose.

    Returns {"total": float, "aleatoric": float, "epistemic": float,
             "n_policies": int}.

    Caveat to state in any write-up: checkpoints of a single training run are a
    heavily correlated ensemble, so this understates epistemic uncertainty relative
    to independently-seeded models. It is still comparable ACROSS doses, which is the
    axis Study E cares about.
    """
    raise NotImplementedError("uncertainty work: implement epistemic_aleatoric_split")


def _sample_scalars(sample: Sample) -> dict:
    """Per-sample NLL / top-k entropy / tail mass, computed once and cached on the sample.

    The group metrics riding on these are plain means over samples, so caching makes the
    k ladder cost one pass over the tokens instead of one per (k, replicate) -- ~15 min
    per dose instead of hours. `subsample` returns the same Sample objects every draw,
    which is what makes an instance cache work.
    """
    cached = getattr(sample, "_unc_scalars", None)
    if cached is None:
        nll = sequence_nll(sample)["nll"] if sample.has_logprobs else None
        # has_token_entropy, not has_topk: a --logprobs_store entropy run carries the
        # per-token entropy precomputed and NO top-k table, so gating on has_topk
        # silently returned None for both entropy columns on those dumps.
        topk = mean_token_entropy(sample) if sample.has_token_entropy else None
        cached = {"nll": nll,
                  "token_entropy": topk["mean"] if topk else None,
                  "tail_mass": topk["tail_mass_mean"] if topk else None}
        sample._unc_scalars = cached        # noqa: SLF001 -- deliberate memo on our own type
    return cached


def uncertainty_at_k(ps: PromptSamples, k: int, seed: int = 0,
                     replicates: int = 8) -> dict:
    """Your metrics at GRPO group size k, for one prompt -- the entropy analogue of
    passk_math.group_metrics.

    This is the shape the rest of the study reports in, and the reason it matters:
    GRPO never sees 100 samples, it sees `num_generations` (8 or 16). A metric quoted
    only at k=100 describes a regime that never occurs in training. `grad_available`
    is 0.535 at k=8 versus 0.850 at k=100 on the same samples -- a k-only-at-n number
    would overstate it by 60%.

    Average over `replicates` independent k-subsets (see `subsample`) and return the
    spread, since unlike pass@k these estimators have no closed form.

    METRICS COVERED, and why not all eight: `predictive_entropy` and `sequence_nll`
    need only `sampled_logprob`; `mean_token_entropy` needs the top-k table and so is
    reported with its `tail_mass` (the truncation error bar); `umpire` needs the
    embedding sidecar and is skipped -- None, not raised -- when the group has no
    embeddings, because a k-curve should degrade to blank columns rather than abort.
    `semantic_entropy` and `epistemic_aleatoric_split` are not included: the first was
    dropped after measurement (answer extraction covers only 45% of samples and misses
    exactly the length-capped ones, so its clusters would mostly encode "did the
    completion terminate"), and the second is a cross-dose quantity that has no meaning
    for a single prompt.

    At k == len(ps.samples) there is exactly ONE subset, so the replicates would be
    identical draws; `n_replicates` drops to 1 and every `std` is 0.0 by construction.
    That is the deterministic top rung of the ladder, not a suspiciously tight estimate.

    Returns:
        {"k": k, "n_replicates": int, "n_samples": int,
         "predictive_entropy": {"mean": float | None, "std": float | None},
         "token_entropy":      {"mean": ..., "std": ...},   # top-k lower bound
         "tail_mass":          {"mean": ..., "std": ...},   # error bar on the above
         "logdet_term":        {"mean": ..., "std": ...},   # UMPIRE, embeddings only
         "quadratic_entropy":  {"mean": ..., "std": ...},
         "umpire":             {"mean": ..., "std": ...}}
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k > len(ps.samples):
        raise ValueError(f"k={k} > {len(ps.samples)} samples for prompt {ps.prompt_idx}")
    if replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {replicates}")

    n_replicates = 1 if k == len(ps.samples) else replicates
    draws: dict[str, list[float]] = {name: [] for name in
                                     ("predictive_entropy", "token_entropy", "tail_mass",
                                      "logdet_term", "quadratic_entropy", "umpire")}
    for replicate in range(n_replicates):
        sub = subsample(ps, k, seed=seed, replicate=replicate)

        # Both are MEANS OVER SAMPLES of a per-sample scalar, so a subset's value is the
        # mean of the cached values -- identical to calling them on `sub`. See
        # _sample_scalars for why this matters.
        scalars = [_sample_scalars(s) for s in sub]
        for key, field_name in (("predictive_entropy", "nll"),
                                ("token_entropy", "token_entropy"),
                                ("tail_mass", "tail_mass")):
            vals = [c[field_name] for c in scalars if c[field_name] is not None]
            if vals:
                draws[key].append(sum(vals) / len(vals))

        # umpire's log-det is JOINT over the group, so it cannot be cached per sample.
        # It also raises on a sample that never went through the embedding pass, which is
        # right for a metric call and wrong here, so the group is checked first.
        if all(s.embedding is not None for s in sub):
            u = umpire(sub)
            for key in ("logdet_term", "quadratic_entropy", "umpire"):
                if u[key] is not None:
                    draws[key].append(u[key])

    out: dict = {"k": k, "n_replicates": n_replicates, "n_samples": len(ps.samples)}
    for name, vals in draws.items():
        out[name] = {"mean": (sum(vals) / len(vals)) if vals else None,
                     "std": (statistics.pstdev(vals) if len(vals) > 1 else
                             (0.0 if vals else None))}
    return out


def uncertainty_curve(completions_path: str, logprobs_path: str | None = None,
                      ks: list[int] | None = None, seed: int = 0,
                      replicates: int = 8, max_prompts: int | None = None,
                      embeddings_path: str | None = None,
                      embedding_variant: str = "full") -> dict:
    """Whole-dose entry point: mean of `uncertainty_at_k` over all prompts, per k.

    Mirrors passk_math.pass_at_k_curve, and returns the same {str(k): {...}} shape so
    the results collector can pick it up with the existing by_k machinery
    (scripts/collect_openr1_results.py reads by_k straight into CSVs and plots).

    Streams via `load_prompt_samples`, so it is safe on a 10 GB logprobs dump.

    FLAT SCALARS, not the nested {"mean","std"} that `uncertainty_at_k` returns. That is
    deliberate: `emit_by_k` writes `by_k[str(k)][metric]` straight into a CSV cell, so a
    nested dict would land in the file as a stringified dict. The replicate spread is
    kept as a sibling `<metric>_std` key -- the mean over prompts of each prompt's own
    replicate std, i.e. how much the k-subsampling moves a single prompt, NOT the spread
    across prompts. Add the names you want plotted to BY_K_METRICS in
    collect_openr1_results.py; unknown keys there are ignored, so extra ones are safe.

    A metric with no data at a given k (no logprobs, no embedding sidecar) is None
    rather than absent, so every k carries the same keys and the CSV columns line up.

    `embeddings_path` / `embedding_variant` are forwarded to `load_prompt_samples`; the
    UMPIRE columns are None unless a sidecar covers the dump (it is auto-discovered by
    name when the npz sits beside the dump, which it does not here -- the embeddings live
    outside the read-only dump directory, so pass the path).

    Returns {str(k): {"predictive_entropy": float | None,
                      "predictive_entropy_std": float | None,
                      "token_entropy": ..., "tail_mass": ..., "umpire": ...,
                      "n_prompts": int, "n_replicates": int}}
    """
    METRICS = ("predictive_entropy", "token_entropy", "tail_mass",
               "logdet_term", "quadratic_entropy", "umpire")
    acc: dict[int, dict[str, list[float]]] = {}
    reps: dict[int, int] = {}
    n_prompts = 0
    ladder: list[int] | None = None

    for ps in load_prompt_samples(completions_path, logprobs_path,
                                  max_prompts=max_prompts,
                                  embeddings_path=embeddings_path,
                                  embedding_variant=embedding_variant):
        if ladder is None:
            ladder = k_curve_from(len(ps.samples), ks)
            acc = {k: {m: [] for m in METRICS} for k in ladder}
        for k in ladder:
            if k > len(ps.samples):
                continue        # a short prompt cannot answer the top of the ladder
            at_k = uncertainty_at_k(ps, k, seed=seed, replicates=replicates)
            reps[k] = at_k["n_replicates"]
            for m in METRICS:
                if at_k[m]["mean"] is not None:
                    acc[k][m].append(at_k[m]["mean"])
                    acc[k].setdefault(m + "_std", []).append(at_k[m]["std"])
        n_prompts += 1

    if ladder is None:
        raise ValueError(f"no prompts loaded from {completions_path}")

    def mean(vals: list[float]) -> float | None:
        return sum(vals) / len(vals) if vals else None

    return {str(k): {**{m: mean(acc[k][m]) for m in METRICS},
                     **{m + "_std": mean(acc[k].get(m + "_std", [])) for m in METRICS},
                     "n_prompts": len(acc[k]["predictive_entropy"]) or n_prompts,
                     "n_replicates": reps.get(k, replicates)}
            for k in ladder}
