"""Tests for the uncertainty side-channel's DATA layer.

Covers loading/joining/subsampling -- the parts that are implemented. The metric
functions are skeletons; each gets an is-still-a-skeleton check that will start
failing (with a clear message) once it is filled in, at which point replace it with
a real test of the estimator.

    PYTHONPATH=src python tests/test_uncertainty.py
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from sft2rl import uncertainty as U  # noqa: E402

FAILED = []


def check(name, fn):
    try:
        fn()
        print(f"  ok   {name}")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL {name}: {type(e).__name__}: {e}")
        FAILED.append(name)


def _write(tmp, n_prompts=3, n_samples=4, topk=3, text_per_prompt=2, with_lp=True):
    """A miniature pair of dumps in exactly the layout probe_learnability writes."""
    cpath = os.path.join(tmp, "x.json.completions.jsonl.gz")
    lpath = os.path.join(tmp, "x.json.logprobs.jsonl.gz")
    with gzip.open(cpath, "wt") as f:
        f.write(json.dumps({"_meta": {"n_prompts": n_prompts, "n_samples_each": n_samples,
                                      "text_kept_per_prompt": text_per_prompt}}) + "\n")
        for pi in range(n_prompts):
            for ci in range(n_samples):
                rec = {"prompt_idx": pi, "sample_idx": ci,
                       "finish_reason": "stop" if ci % 2 == 0 else "length",
                       "n_tokens": 5 + ci, "score": 1.0 if ci == 0 else 0.0}
                if ci < text_per_prompt:
                    rec["text"] = f"p{pi}s{ci} \\boxed{{{ci}}}"
                    rec["answer"] = str(pi)
                f.write(json.dumps(rec) + "\n")
    if not with_lp:
        return cpath, None
    with gzip.open(lpath, "wt") as f:
        f.write(json.dumps({"_meta": {"logprobs_topk": topk}}) + "\n")
        for pi in range(n_prompts):
            for ci in range(n_samples):
                nt = 5 + ci
                f.write(json.dumps({
                    "prompt_idx": pi, "sample_idx": ci,
                    "token_ids": list(range(nt)),
                    "sampled_logprob": [-0.5] * nt,
                    "topk_ids": [[0, 1, 2]] * nt,
                    "topk_logprobs": [[-0.5, -1.5, -2.5]] * nt,
                }) + "\n")
    return cpath, lpath


def t_join():
    with tempfile.TemporaryDirectory() as tmp:
        c, _ = _write(tmp)
        got = list(U.load_prompt_samples(c))
        assert len(got) == 3, len(got)
        assert [p.prompt_idx for p in got] == [0, 1, 2]
        for p in got:
            assert len(p) == 4, len(p)
            assert [s.sample_idx for s in p.samples] == [0, 1, 2, 3]
            # logprobs sidecar auto-discovered by name
            assert all(s.has_logprobs for s in p.samples), "logprobs not joined"
            assert all(s.has_topk for s in p.samples)
            assert len(p.samples[0].token_ids) == 5
            assert len(p.samples[3].sampled_logprob) == 8


def t_no_logprobs():
    """Text-only dumps (what the existing sweep already produced) must still load."""
    with tempfile.TemporaryDirectory() as tmp:
        c, _ = _write(tmp, with_lp=False)
        got = list(U.load_prompt_samples(c))
        assert len(got) == 3
        assert all(not s.has_logprobs for p in got for s in p.samples)
        assert got[0].samples[0].text is not None


def t_partial_logprobs():
    """A logprobs file missing some samples must not misalign the rest."""
    with tempfile.TemporaryDirectory() as tmp:
        c, lp = _write(tmp)
        rows = [json.loads(x) for x in gzip.open(lp, "rt") if x.strip()]
        keep = [r for r in rows
                if "_meta" in r or not (r["prompt_idx"] == 1 and r["sample_idx"] in (0, 2))]
        with gzip.open(lp, "wt") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        got = list(U.load_prompt_samples(c, lp))
        have = {(s.prompt_idx, s.sample_idx): s.has_logprobs
                for p in got for s in p.samples}
        assert have[(1, 0)] is False and have[(1, 2)] is False, "dropped rows still joined"
        assert have[(1, 1)] and have[(1, 3)], "surviving rows lost"
        assert have[(2, 0)], "misaligned after a gap"


def t_props():
    with tempfile.TemporaryDirectory() as tmp:
        c, _ = _write(tmp)
        p = next(iter(U.load_prompt_samples(c)))
        assert p.n_correct == 1
        assert p.samples[0].correct and not p.samples[1].correct
        assert p.samples[0].terminated and not p.samples[1].terminated
        assert p.scores == [1.0, 0.0, 0.0, 0.0]


def t_subsample():
    with tempfile.TemporaryDirectory() as tmp:
        c, _ = _write(tmp, n_samples=8)
        p = next(iter(U.load_prompt_samples(c)))
        a = [s.sample_idx for s in U.subsample(p, 4, seed=1)]
        b = [s.sample_idx for s in U.subsample(p, 4, seed=1)]
        assert a == b, "not deterministic in (prompt, k, seed, replicate)"
        assert len(set(a)) == 4, "drew with replacement"
        c2 = [s.sample_idx for s in U.subsample(p, 4, seed=1, replicate=1)]
        assert a != c2, "replicates are not independent draws"
        try:
            U.subsample(p, 99)
        except ValueError:
            pass
        else:
            raise AssertionError("k > n must raise")


def t_tail_mass():
    assert U.tail_mass([]) == 1.0
    import math
    assert abs(U.tail_mass([math.log(0.5), math.log(0.3)]) - 0.2) < 1e-9
    # numerical overshoot must clamp, not go negative
    assert U.tail_mass([math.log(0.6), math.log(0.6)]) == 0.0


def t_k_curve():
    assert U.k_curve_from(100) == [1, 2, 4, 8, 16, 32, 64, 100]
    assert U.k_curve_from(8) == [1, 2, 4, 8]


def t_spearman():
    assert U.spearman([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert U.spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == -1.0
    # ties get average ranks; non-numeric pairs are skipped, <3 pairs -> None
    assert abs(U.spearman([1, 2, 2, 4], [1, 2, 3, 4]) - 0.9487) < 1e-3
    assert U.spearman(["—", "0.5", 0.7, 0.9], [0, 1, 2, 3]) == 1.0
    assert U.spearman(["—", "—", 1, 2], [0, 1, 2, 3]) is None
    assert U.spearman([1, 1, 1, 1], [1, 2, 3, 4]) is None


def t_matrix_helpers():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "m.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            f.write("section,metric,p00,p20,p40,p60,p80,p100,rho_vs_bench\n")
            f.write(f"Post-RL,{U.MATRIX_RHO_TARGET},"
                    "0.354,0.574,0.576,0.579,0.558,0.545,+1.00\n")
        U.add_metric_rows({"toy_entropy@8": [1.8, 0.5, 0.5, 0.48, 0.52, 0.55]},
                          section="Uncertainty side-channel", csv_path=p)
        rows = U.load_matrix(p)
        assert rows[-1]["metric"] == "toy_entropy@8"
        assert rows[-1]["p00"] == "1.800" and rows[-1]["rho_vs_bench"].startswith(("+", "-"))
        # replacing the same name is idempotent, None renders as '—'
        U.add_metric_rows({"toy_entropy@8": [None, 0.5, 0.5, 0.48, 0.52, 0.55]},
                          section="Uncertainty side-channel", csv_path=p)
        rows = U.load_matrix(p)
        assert sum(r["metric"] == "toy_entropy@8" for r in rows) == 1
        assert rows[-1]["p00"] == "—"
        assert U.matrix_row("toy_entropy@8", p)[0] is None
        cmp = U.compare_rows("toy_entropy@8", U.MATRIX_RHO_TARGET, p)
        assert cmp["n_pairs"] == 5 and -1.0 <= cmp["spearman"] <= 1.0
        try:
            U.add_metric_rows({"bad": [1, 2, 3]}, section="x", csv_path=p)
        except ValueError:
            pass
        else:
            raise AssertionError("wrong-length row must raise")


def _mk(rows, **kw):
    """One Sample carrying `rows` as its top-k logprob table."""
    return U.Sample(prompt_idx=0, sample_idx=0, finish_reason="stop",
                    n_tokens=len(rows), score=1.0, topk_logprobs=rows, **kw)


def t_mean_token_entropy():
    import math
    log = math.log

    # Hand-computable: a uniform top-4 holding ALL the mass has H = log 4 per step.
    uni = [log(0.25)] * 4
    r = U.mean_token_entropy(_mk([uni, uni]))
    assert abs(r["mean"] - log(4)) < 1e-12, r["mean"]
    assert abs(r["tail_mass_mean"]) < 1e-12 and r["n_positions"] == 2
    assert r["estimator"] == "topk-truncated" and r["length_normalise"] is True

    # A uniform top-4 holding only HALF the mass: the truncated sum is
    # -4 * (1/8) log(1/8) = 0.5*log4 + 0.5*log2, and renormalising recovers log 4.
    half = [log(0.125)] * 4
    assert abs(U.mean_token_entropy(_mk([half]))["mean"]
               - (0.5 * log(4) + 0.5 * log(2))) < 1e-12
    assert abs(U.mean_token_entropy(_mk([half]), renormalise=True)["mean"]
               - log(4)) < 1e-12
    assert abs(U.mean_token_entropy(_mk([half]))["tail_mass_mean"] - 0.5) < 1e-12
    assert U.mean_token_entropy(_mk([half]), renormalise=True)["estimator"] \
        == "topk-renormalised"

    # A certain step (p = 1) contributes 0; length_normalise=False sums instead of
    # averaging, so it scales with length while the default does not.
    s = _mk([uni, [0.0], uni])
    assert abs(U.mean_token_entropy(s)["mean"] - 2 * log(4) / 3) < 1e-12
    assert abs(U.mean_token_entropy(s, length_normalise=False)["mean"]
               - 2 * log(4)) < 1e-12

    # Steps vLLM omitted are skipped and counted, never scored as 0.0 (which would
    # read as maximal confidence and pull the mean down).
    r = U.mean_token_entropy(_mk([uni, [], uni]))
    assert r["n_missing"] == 1 and r["n_positions"] == 2
    assert abs(r["mean"] - log(4)) < 1e-12

    # Nothing scorable -> None, not a plausible number.
    r = U.mean_token_entropy(_mk([[], []]))
    assert r["mean"] is None and r["n_positions"] == 0 and r["n_missing"] == 2
    assert r["tail_mass_mean"] is None

    # The per-sample values are what the k-resolved layer averages; a group mean is
    # just a mean over them, and is weight-explicit at that call site.
    h = [U.mean_token_entropy(x)["mean"] for x in (_mk([uni]), _mk([[0.0]] * 3))]
    assert abs(sum(h) / len(h) - log(4) / 2) < 1e-12

    # A sample with no top-k table raises rather than returning a plausible number.
    try:
        U.mean_token_entropy(U.Sample(0, 0, "stop", 3, 1.0))
    except ValueError:
        pass
    else:
        raise AssertionError("a sample without top-k logprobs must raise")


def t_sequence_nll():
    # Hand-computable sequence: total NLL = 3, mean token NLL = 1.
    s = U.Sample(0, 0, "stop", 3, 1.0,
                 sampled_logprob=[-0.5, -1.0, -1.5])
    r = U.sequence_nll(s)
    assert abs(r["nll"] - 1.0) < 1e-12
    assert abs(r["nll_per_token"] - 1.0) < 1e-12
    assert r["n_tokens"] == 3 and r["n_missing"] == 0
    assert r["length_normalise"] is True

    r = U.sequence_nll(s, length_normalise=False)
    assert abs(r["nll"] - 3.0) < 1e-12
    assert abs(r["nll_per_token"] - 1.0) < 1e-12
    assert r["length_normalise"] is False

    # Missing positions are skipped and counted, matching _first_gen_nll.
    s = U.Sample(0, 1, "stop", 3, 0.0,
                 sampled_logprob=[-0.5, None, -2.5])
    r = U.sequence_nll(s)
    assert abs(r["nll"] - 1.5) < 1e-12
    assert r["n_tokens"] == 2 and r["n_missing"] == 1

    # An empty usable set is explicit, never a plausible zero-loss sequence.
    s = U.Sample(0, 2, "stop", 2, 0.0, sampled_logprob=[None, None])
    r = U.sequence_nll(s)
    assert r["nll"] is None and r["nll_per_token"] is None
    assert r["n_tokens"] == 0 and r["n_missing"] == 2

    # No side-channel record is different from a record with missing positions.
    try:
        U.sequence_nll(U.Sample(0, 3, "stop", 2, 0.0))
    except ValueError:
        pass
    else:
        raise AssertionError("a sample without sampled logprobs must raise")

    # Stored logprobs must describe probabilities and therefore cannot be positive.
    try:
        U.sequence_nll(U.Sample(
            0, 4, "stop", 1, 0.0, sampled_logprob=[0.1]))
    except ValueError:
        pass
    else:
        raise AssertionError("a positive logprob must raise")


def t_predictive_entropy():
    # Sequence totals are 3 and 4 nats; their per-token NLLs are 1 and 2 nats.
    samples = [
        U.Sample(0, 0, "stop", 3, 1.0,
                 sampled_logprob=[-0.5, -1.0, -1.5]),
        U.Sample(0, 1, "stop", 2, 0.0,
                 sampled_logprob=[-2.0, -2.0]),
    ]
    r = U.predictive_entropy(samples)
    assert abs(r["entropy"] - 1.5) < 1e-12
    assert r["per_sample"] == [1.0, 2.0]
    assert r["n_samples"] == 2 and r["n_missing"] == 0
    assert r["n_tokens"] == 5 and r["n_missing_tokens"] == 0
    assert r["length_normalise"] is True

    r = U.predictive_entropy(samples, length_normalise=False)
    assert abs(r["entropy"] - 3.5) < 1e-12
    assert r["per_sample"] == [3.0, 4.0]
    assert r["length_normalise"] is False

    # A present but entirely unusable record is skipped and diagnosed.
    missing = U.Sample(0, 2, "stop", 2, 0.0,
                       sampled_logprob=[None, None])
    r = U.predictive_entropy([*samples, missing])
    assert abs(r["entropy"] - 1.5) < 1e-12
    assert r["n_samples"] == 2 and r["n_missing"] == 1
    assert r["n_missing_tokens"] == 2

    # If every record is unusable, return an honest empty estimate.
    r = U.predictive_entropy([missing])
    assert r["entropy"] is None and r["per_sample"] == []
    assert r["n_samples"] == 0 and r["n_missing"] == 1

    try:
        U.predictive_entropy([])
    except ValueError:
        pass
    else:
        raise AssertionError("an empty sample group must raise")

    # An absent sidecar is a data error and must not be silently skipped.
    try:
        U.predictive_entropy([U.Sample(0, 3, "stop", 2, 0.0)])
    except ValueError:
        pass
    else:
        raise AssertionError("a sample without logprobs must raise")


def t_final_answer_extraction():
    """scripts/embed_completions.py's answer parser -- what the `final` variant embeds."""
    sys.path.insert(0, os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from embed_completions import extract_final_answer as f

    assert f(r"blah \boxed{42} done") == "42"
    # Last box wins, and nested braces survive (\frac would break a naive regex).
    assert f(r"first \boxed{1} then \boxed{\frac{a}{b}}") == r"\frac{a}{b}"
    assert f(r"reasoning \boxed{x^2 + \frac{1}{2}}") == r"x^2 + \frac{1}{2}"
    # The 8192-token cap lands mid-answer often; an unclosed box is not an answer.
    assert f(r"cut off mid \boxed{12") is None
    assert f(r"\boxed{}") is None
    # math_reward.py names both formats in this mixture, so both are honoured.
    assert f("so the\nAnswer: $17$\n") == "17"
    assert f("Answer: 3\nAnswer: 9") == "9"
    assert f("no answer at all here") is None


def t_embeddings_join():
    """The embeddings sidecar joins by name and honours the None-vs-[] convention."""
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        c, _ = _write(tmp, n_prompts=2, n_samples=3)
        epath = c.replace(".completions.jsonl.gz", ".embeddings.npz")
        # Every (0, *) sample plus (1, 0); (0, 1) ran but had nothing to embed. (1, 1)
        # and (1, 2) are absent from the file entirely.
        rows = [(0, 0), (0, 1), (0, 2), (1, 0)]
        has_full = [True, False, True, True]
        np.savez(epath,
                 prompt_idx=np.array([r[0] for r in rows], dtype=np.int32),
                 sample_idx=np.array([r[1] for r in rows], dtype=np.int32),
                 full=np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                               dtype=np.float16),
                 has_full=np.array(has_full, dtype=bool),
                 final=np.array([[1.0, 0.0]] * 4, dtype=np.float16),
                 has_final=np.array([True] * 4, dtype=bool),
                 meta=np.array(json.dumps({"policy": "toy"})))

        got = {(s.prompt_idx, s.sample_idx): s.embedding
               for p in U.load_prompt_samples(c) for s in p.samples}
        assert got[(0, 0)] == [1.0, 0.0]          # embedded
        assert got[(0, 1)] == []                  # ran, nothing to embed -> umpire skips
        assert got[(1, 1)] is None                # absent -> umpire raises
        assert got[(1, 2)] is None

        # The variant is a load-time choice; 'final' differs from 'full' here.
        got = {(s.prompt_idx, s.sample_idx): s.embedding
               for p in U.load_prompt_samples(c, embedding_variant="final")
               for s in p.samples}
        assert got[(0, 1)] == [1.0, 0.0]

        emb = U.load_embeddings(epath, "full")
        assert set(emb) == set(rows) and emb[(0, 2)] == [0.0, 1.0]

        try:
            U.load_embeddings(epath, "nope")
        except ValueError as e:
            assert "final" in str(e) and "full" in str(e), str(e)
        else:
            raise AssertionError("an unknown variant must raise and list what exists")

        # No sidecar at all leaves every embedding None, as before.
        os.remove(epath)
        assert all(s.embedding is None
                   for p in U.load_prompt_samples(c) for s in p.samples)


def t_umpire():
    import math

    # Two orthogonal unit embeddings: kernel is I, so both eigenvalues are 1 and the
    # log-det term is 2*log(1+jitter)/(2*2) ~= 0 -- maximal diversity.
    samples = [
        U.Sample(0, 0, "stop", 2, 1.0, sampled_logprob=[-0.5, -0.5],
                 embedding=[1.0, 0.0]),
        U.Sample(0, 1, "stop", 2, 0.0, sampled_logprob=[-1.0, -1.0],
                 embedding=[0.0, 3.0]),      # unnormalised on purpose
    ]
    r = U.umpire(samples, alpha=1.0, jitter=1e-8)
    assert abs(r["logdet_term"] - math.log(1 + 1e-8) / 2) < 1e-12
    assert r["n_embedded"] == 2
    assert r["embedding_dim"] == 2 and r["n_scored"] == 2

    # Per-token NLLs are 0.5 and 1.0 nats; sequence totals are 1.0 and 2.0.
    expected_norm = ((1 - math.exp(-0.5)) + (1 - math.exp(-1.0))) / 2
    expected_raw = ((1 - math.exp(-1.0)) + (1 - math.exp(-2.0))) / 2
    assert abs(r["quadratic_entropy"] - expected_norm) < 1e-12
    assert abs(r["umpire"] - (r["logdet_term"] + expected_norm)) < 1e-12
    assert r["length_normalise"] is True

    # length_normalise switches the incoherence term to the raw sequence probability.
    r_raw = U.umpire(samples, length_normalise=False)
    assert abs(r_raw["quadratic_entropy"] - expected_raw) < 1e-12
    assert abs(r_raw["umpire"] - (r_raw["logdet_term"] + expected_raw)) < 1e-12
    assert r_raw["length_normalise"] is False

    # alpha scales only the incoherence term.
    r2 = U.umpire(samples, alpha=2.0)
    assert abs(r2["umpire"] - (r2["logdet_term"] + 2.0 * expected_norm)) < 1e-12

    # Identical embeddings are rank one, so the jitter -- not the data -- sets the
    # floor, and moving the jitter moves the value.
    same = [U.Sample(0, i, "stop", 1, 0.0, sampled_logprob=[-1.0], embedding=[1.0, 0.0])
            for i in range(2)]
    r = U.umpire(same, jitter=1e-8)
    # Loose tolerance on purpose: fast_logdet goes through LU, which on a jittered
    # singular kernel is a few ulps off the eigenvalue sum this expectation uses.
    assert abs(r["logdet_term"]
               - (math.log(2 + 1e-8) + math.log(1e-8)) / 4) < 1e-7
    assert U.umpire(same, jitter=1e-6)["logdet_term"] > r["logdet_term"]

    # A collapsed kernel is clamped to the lowest log det k unit vectors admit rather
    # than reported as -inf, and the clamp is flagged. 64 copies of one embedding sit
    # exactly on that floor, and LU lands a few 1e-7 below it, so the clamp fires.
    collapsed = [U.Sample(0, i, "stop", 1, 0.0, sampled_logprob=[-1.0],
                          embedding=[1.0, 0.0, 0.0]) for i in range(64)]
    r = U.umpire(collapsed, jitter=1e-8)
    floor = (math.log(64 + 1e-8) + 63 * math.log(1e-8)) / (2 * 64)
    assert abs(r["logdet_term"] - floor) < 1e-12
    assert math.isfinite(r["umpire"])
    # The floor is a floor: no group of unit vectors can score below it.
    assert U.umpire(samples)["logdet_term"] > floor

    # Raw sequence probability underflows at realistic lengths: the term pins at 1.0.
    long_samples = [
        U.Sample(0, i, "stop", 4000, 0.0, sampled_logprob=[-0.5] * 4000,
                 embedding=[1.0, 0.0]) for i in range(2)]
    assert U.umpire(long_samples, length_normalise=False)["quadratic_entropy"] == 1.0
    # The length-normalised term stays informative on exactly the same samples.
    assert abs(U.umpire(long_samples)["quadratic_entropy"]
               - (1 - math.exp(-0.5))) < 1e-12

    # [] means the embedding pass ran and had nothing to embed: skip and count it.
    partial = [samples[0], U.Sample(0, 2, "stop", 1, 0.0, sampled_logprob=[-1.0],
                                    embedding=[])]
    r = U.umpire(partial)
    assert r["n_embedded"] == 1 and r["n_missing_embedding"] == 1
    assert r["n_scored"] == 2          # the terms cover different sample sets

    # Nothing embedded at all is an honest None, not a zero.
    r = U.umpire([U.Sample(0, 3, "stop", 1, 0.0, sampled_logprob=[-1.0], embedding=[])])
    assert r["logdet_term"] is None and r["umpire"] is None
    assert r["quadratic_entropy"] is not None

    # A sample that never went through the embedding pass is a data error.
    try:
        U.umpire([U.Sample(0, 4, "stop", 1, 0.0, sampled_logprob=[-1.0])])
    except ValueError:
        pass
    else:
        raise AssertionError("a sample with embedding=None must raise")

    for bad, why in [([], "an empty sample group must raise"),
                     (None, None)]:
        if bad is None:
            continue
        try:
            U.umpire(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(why)

    # jitter is a declared resolution floor, so a non-positive one is meaningless.
    try:
        U.umpire(samples, jitter=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("a non-positive jitter must raise")

    # Mismatched embedding widths would silently corrupt the kernel.
    try:
        U.umpire([samples[0],
                  U.Sample(0, 5, "stop", 1, 0.0, sampled_logprob=[-1.0],
                           embedding=[1.0, 0.0, 0.0])])
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent embedding dimensions must raise")


def t_fit_umpire_alpha():
    rows = [{"logdet_term": -2.0 * i, "quadratic_entropy": 0.5}
            for i in range(1, 21)]
    r = U.fit_umpire_alpha(rows, dev_ratio=0.5, seed=10)
    assert r["n_dev"] == 10 and r["n_dropped"] == 0
    assert abs(r["alpha"] - abs(r["median_logdet"] / 0.5)) < 1e-12
    assert r["dev_ratio"] == 0.5 and r["seed"] == 10

    # Deterministic in the seed, and the split is what makes it dose-specific.
    assert U.fit_umpire_alpha(rows, dev_ratio=0.5, seed=10) == r
    assert U.fit_umpire_alpha(rows, dev_ratio=0.5, seed=11) != r

    # Rows with an unusable term are dropped from the fit, not counted as zero.
    mixed = [{"logdet_term": -4.0, "quadratic_entropy": 0.5},
             {"logdet_term": None, "quadratic_entropy": 0.5}]
    r = U.fit_umpire_alpha(mixed, dev_ratio=1.0)
    assert r["n_dev"] == 1 and r["n_dropped"] == 1 and abs(r["alpha"] - 8.0) < 1e-12

    for bad_rows, kwargs, why in [
            ([], {}, "an empty row set must raise"),
            (rows, {"dev_ratio": 0.0}, "a zero dev_ratio must raise"),
            ([{"logdet_term": None, "quadratic_entropy": None}], {"dev_ratio": 1.0},
             "an all-unusable dev split must raise"),
            ([{"logdet_term": -1.0, "quadratic_entropy": 0.0}], {"dev_ratio": 1.0},
             "a zero median incoherence must raise")]:
        try:
            U.fit_umpire_alpha(bad_rows, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(why)


def t_uncertainty_at_k():
    import math

    # A uniform top-3 table has entropy exactly log 3 -- the hand-computable case.
    uniform = [math.log(1 / 3)] * 3
    samples = [U.Sample(0, i, "stop", 2, 1.0,
                        sampled_logprob=[-0.5 * (1 + i % 3), -0.5],
                        topk_logprobs=[uniform, uniform]) for i in range(8)]
    ps = U.PromptSamples(0, samples)

    r = U.uncertainty_at_k(ps, 4, replicates=3)
    assert abs(r["token_entropy"]["mean"] - math.log(3)) < 1e-12
    assert r["token_entropy"]["std"] == 0.0          # every sample has the same table
    assert abs(r["tail_mass"]["mean"]) < 1e-12       # a full uniform table hides nothing
    assert r["k"] == 4 and r["n_samples"] == 8 and r["n_replicates"] == 3

    # The cached per-sample path must equal calling the metrics on the same draws.
    direct = [U.predictive_entropy(U.subsample(ps, 4, seed=0, replicate=rep))["entropy"]
              for rep in range(3)]
    assert abs(r["predictive_entropy"]["mean"] - sum(direct) / 3) < 1e-12
    assert r["predictive_entropy"]["std"] > 0.0      # the draws genuinely differ

    # k == n admits exactly one subset, so replicates collapse and the spread is 0.
    r = U.uncertainty_at_k(ps, 8, replicates=5)
    assert r["n_replicates"] == 1 and r["predictive_entropy"]["std"] == 0.0

    # Metrics whose inputs are absent are None, not 0.0 -- no embeddings here.
    assert r["umpire"]["mean"] is None and r["logdet_term"]["mean"] is None
    # ...and no top-k table means no token entropy, while the logprob metrics survive.
    bare = U.PromptSamples(1, [U.Sample(1, i, "stop", 1, 0.0, sampled_logprob=[-1.0])
                               for i in range(4)])
    r = U.uncertainty_at_k(bare, 2)
    assert r["token_entropy"]["mean"] is None and r["tail_mass"]["mean"] is None
    assert abs(r["predictive_entropy"]["mean"] - 1.0) < 1e-12

    for bad, why in ((0, "k < 1 must raise"), (99, "k > n must raise")):
        try:
            U.uncertainty_at_k(ps, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(why)
    try:
        U.uncertainty_at_k(ps, 4, replicates=0)
    except ValueError:
        pass
    else:
        raise AssertionError("replicates < 1 must raise")


def t_uncertainty_curve():
    """The whole-dose entry point, in the {str(k): {...}} shape collect_openr1 ingests."""
    with tempfile.TemporaryDirectory() as tmp:
        c, _ = _write(tmp, n_prompts=3, n_samples=4)
        curve = U.uncertainty_curve(c, replicates=2)

        assert list(curve) == ["1", "2", "4"], list(curve)   # the shared k ladder
        for k, row in curve.items():
            # FLAT scalars: emit_by_k writes by_k[k][metric] straight into a CSV cell,
            # so a nested {"mean": ...} here would land in the file as a stringified dict.
            for name, v in row.items():
                assert not isinstance(v, dict), f"{k}/{name} is nested"
            assert row["n_prompts"] == 3
            assert row["predictive_entropy"] is not None
            assert row["predictive_entropy_std"] is not None
            assert row["umpire"] is None          # no embeddings sidecar in this dump

        # Every sample has per-token NLL 0.5, so the mean is 0.5 at every k, and at k=n
        # the single possible subset makes the replicate spread exactly 0.
        assert abs(curve["2"]["predictive_entropy"] - 0.5) < 1e-12
        assert curve["4"]["n_replicates"] == 1 and curve["4"]["predictive_entropy_std"] == 0.0

        # Truncating the prompt count must not change the shape, only the averages.
        assert list(U.uncertainty_curve(c, max_prompts=1, replicates=2)) == ["1", "2", "4"]


def t_skeletons():
    """Every metric is still a skeleton. Replace each check as it is implemented."""
    todo = ["semantic_entropy", "epistemic_aleatoric_split"]
    import inspect
    for name in todo:
        fn = getattr(U, name)
        src = inspect.getsource(fn)
        if "NotImplementedError" not in src:
            raise AssertionError(
                f"{name} looks implemented -- replace its skeleton check in "
                f"tests/test_uncertainty.py with a real test of the estimator")


if __name__ == "__main__":
    print("uncertainty data layer")
    for n, f in [("join completions+logprobs", t_join),
                 ("loads without logprobs", t_no_logprobs),
                 ("partial logprobs stay aligned", t_partial_logprobs),
                 ("sample properties", t_props),
                 ("subsample determinism", t_subsample),
                 ("tail_mass", t_tail_mass),
                 ("k ladder matches passk_math", t_k_curve),
                 ("spearman", t_spearman),
                 ("study-e matrix helpers", t_matrix_helpers),
                 ("mean_token_entropy", t_mean_token_entropy),
                 ("sequence_nll", t_sequence_nll),
                 ("predictive_entropy", t_predictive_entropy),
                 ("final-answer extraction", t_final_answer_extraction),
                 ("embeddings sidecar join", t_embeddings_join),
                 ("umpire", t_umpire),
                 ("umpire alpha fit", t_fit_umpire_alpha),
                 ("uncertainty_at_k", t_uncertainty_at_k),
                 ("uncertainty_curve", t_uncertainty_curve),
                 ("metrics still skeletons", t_skeletons)]:
        check(n, f)
    print(f"\n{'FAILED: ' + ', '.join(FAILED) if FAILED else 'all passed'}")
    sys.exit(1 if FAILED else 0)
