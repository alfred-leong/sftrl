"""Unit tests for the unbiased pass@k estimator in scripts/probe_learnability.py.

pass@100 is Study E's headline SFT-axis metric and each measurement costs 10k
generations, so the estimator is worth pinning against closed-form values rather than
trusting by inspection.

Run in the sft2rl-rl env:
    PYTHONPATH=src python -m pytest tests/test_passk.py -q
or standalone:
    PYTHONPATH=src python tests/test_passk.py
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from probe_learnability import pass_at_k, pass_at_k_curve  # noqa: E402


def test_degenerate_cases():
    # no correct sample -> pass@k is 0 for every k
    assert pass_at_k(100, 0, 1) == 0.0
    assert pass_at_k(100, 0, 100) == 0.0
    # every sample correct -> pass@k is 1 for every k
    assert pass_at_k(100, 100, 1) == 1.0
    assert pass_at_k(100, 100, 50) == 1.0
    # exactly one correct: pass@1 = 1/n, pass@n = 1
    assert abs(pass_at_k(100, 1, 1) - 0.01) < 1e-12
    assert pass_at_k(100, 1, 100) == 1.0
    # k == n: any c >= 1 is a guaranteed hit
    for c in (1, 7, 99):
        assert pass_at_k(100, c, 100) == 1.0


def test_pass_at_1_is_the_empirical_rate():
    for n, c in [(100, 37), (16, 3), (8, 8), (50, 0)]:
        assert abs(pass_at_k(n, c, 1) - c / n) < 1e-12


def test_monotone_in_k_and_in_c():
    n = 100
    for c in (1, 5, 23, 60):
        vals = [pass_at_k(n, c, k) for k in (1, 2, 4, 8, 16, 32, 64, 100)]
        assert vals == sorted(vals), (c, vals)
    for k in (1, 10, 50):
        vals = [pass_at_k(n, c, k) for c in range(0, n + 1, 10)]
        assert vals == sorted(vals), (k, vals)


def test_matches_hypergeometric_closed_form():
    # pass@2 with c correct out of n: 1 - [(n-c)/n] * [(n-c-1)/(n-1)]
    for n, c in [(100, 10), (100, 55), (16, 2), (8, 5)]:
        expect = 1.0 - ((n - c) / n) * ((n - c - 1) / (n - 1)) if n - c >= 2 else 1.0
        assert abs(pass_at_k(n, c, 2) - expect) < 1e-12, (n, c)


def test_matches_monte_carlo():
    """The estimator should agree with actually drawing k of the n samples."""
    rng = random.Random(0)
    n, c, k, trials = 100, 12, 8, 40000
    pool = [1] * c + [0] * (n - c)
    hits = sum(1 for _ in range(trials) if any(rng.sample(pool, k)))
    mc = hits / trials
    est = pass_at_k(n, c, k)
    assert abs(mc - est) < 0.01, (mc, est)


def test_curve_shape_and_endpoints():
    n = 100
    counts = [0, 1, 50, 100, 3]
    curve = pass_at_k_curve(counts, n)
    assert list(curve) == ["1", "2", "4", "8", "16", "32", "64", "100"]
    # pass@1 is the mean empirical accuracy
    assert abs(curve["1"] - sum(c / n for c in counts) / len(counts)) < 1e-12
    # pass@100 == fraction of prompts with at least one correct sample
    assert abs(curve["100"] - sum(1 for c in counts if c > 0) / len(counts)) < 1e-12
    vals = [curve[k] for k in curve]
    assert vals == sorted(vals), vals


def test_k_greater_than_n_rejected():
    try:
        pass_at_k(16, 4, 100)
    except ValueError:
        return
    raise AssertionError("pass_at_k should refuse k > n rather than extrapolate")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(fns)} PASS@K TESTS PASSED")
