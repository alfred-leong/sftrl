"""Closed-form pass@k and GRPO group statistics.

STDLIB ONLY, on purpose. probe_learnability.py imports vLLM and so can only run in
`sft2rl-rl`, but run_openr1_phase5.sh and run_openr1_pipeline.sh call the analyzers
with a bare `python3` (the base env, which has no vLLM). Keeping the estimators here
lets both sides share one implementation instead of drifting copies.
"""

from __future__ import annotations

from math import comb, sqrt

__all__ = ["pass_at_k", "pass_at_k_curve", "k_curve", "group_metrics"]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k: probability that a random k-subset of the n samples contains
    at least one correct completion, given c of them are correct.

        pass@k = 1 - C(n-c, k) / C(n, k)

    (Chen et al. 2021, HumanEval.) Estimating pass@k from n >= k samples this way is
    far lower-variance than drawing k samples and checking -- which matters here
    because a single dose costs 10k generations.
    """
    if k > n:
        raise ValueError(f"pass@{k} needs at least k samples, have {n}")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def k_curve(ks: list[int] | None, n: int) -> list[int]:
    """The k values to report: powers of two up to n, with n itself always included."""
    out, k = [], 1
    while k < n:
        out.append(k)
        k *= 2
    out.append(n)
    return [k for k in (ks or out) if k <= n]


def pass_at_k_curve(correct_counts: list[int], n: int) -> dict:
    """pass@k averaged over prompts, for k = 1, 2, 4, ... up to n (n always included)."""
    return {str(k): sum(pass_at_k(n, c, k) for c in correct_counts) / len(correct_counts)
            for k in k_curve(None, n)}


def group_metrics(correct_counts: list[int], n: int, ks: list[int] | None = None) -> dict:
    """GRPO's group statistics as a function of GROUP SIZE k, from the same n samples.

    mean_reward_std / grad_available_frac were previously reported only at k=n, but
    GRPO never sees n samples -- it sees `num_generations` (8). The within-group std of
    8 draws is a different, noisier and downward-biased quantity than the std of 100,
    so the operationally relevant number is the one at k=8, not at k=100.

    Everything here is EXACT, not resampled. Drawing k of n samples without replacement
    from a prompt with c correct gives J ~ Hypergeometric(n, c, k), so per prompt:

        pass@k        = P(J >= 1)    = 1 - C(n-c, k) / C(n, k)
        grad_avail@k  = P(0 < J < k) = 1 - [C(n-c, k) + C(c, k)] / C(n, k)
        reward_std@k  = E[ sqrt( (J/k)(1 - J/k) ) ]

    the last being the expected population std of a binary group of k (pstdev, matching
    what the probe reports at k=n). Closed forms keep this consistent with pass_at_k,
    which is unbiased for the same reason -- resampling would add variance to a
    quantity we can write down.

    Computed on the BINARY correctness indicator (the same >=0.999 criterion pass@k
    uses). For the math scorer the GRPO reward IS that indicator, so these are exact
    for Study E; for the fractional `google` scorer they describe the binarised reward,
    not the dense one.
    """
    m = len(correct_counts)
    res = {}
    for k in k_curve(ks, n):
        denom = comb(n, k)
        pk_s = ga_s = rs_s = 0.0
        for c in correct_counts:
            p_none = comb(n - c, k) / denom if (n - c) >= k else 0.0
            p_all = comb(c, k) / denom if c >= k else 0.0
            pk_s += 1.0 - p_none
            # max(0, .) only to kill the -0.0 that floating point leaves at k=1, where
            # p_none + p_all == 1 exactly: a group of one can never have spread.
            ga_s += max(0.0, 1.0 - p_none - p_all)
            acc = 0.0
            for j in range(max(0, k - (n - c)), min(k, c) + 1):
                pj = comb(c, j) * comb(n - c, k - j) / denom
                f = j / k
                acc += pj * sqrt(f * (1.0 - f))
            rs_s += acc
        res[str(k)] = {
            "pass_at_k": pk_s / m,
            # For a binary reward, std>0 and 0<pass<1 are the same event, so
            # learnable_band_frac and grad_available_frac coincide here by construction.
            "grad_available_frac": ga_s / m,
            "learnable_band_frac": ga_s / m,
            "mean_reward_std": rs_s / m,
        }
    return res
