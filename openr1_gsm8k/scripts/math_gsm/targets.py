"""Shared correlation targets for the math-gsm axis (sft2rl/math-gsm, seed1).

  post_sft  held-out benchmark of the SFT CHECKPOINT itself (SFT-metrics.json).
            Greedy decoding + exact match (confirmed by the author), i.e. a
            pass@1-style measurement with no decode variance. Pass@1-style probes
            therefore correlate with it partly BY CONSTRUCTION -- read any such
            correlation against post_sft with that in mind. post_rl carries no
            such coupling.
  post_rl   held-out benchmark of the RL POLICY GRPO produced FROM that
            checkpoint (RL-metrics.json), 1000 optimizer steps

Deliberately NOT shared with scripts/math_openr1/targets.py. That module hardcodes
openr1's benchmark weights, joins RL on `step`, and reads p00 from a `reference`
block; this arm is an unweighted mean over three benchmarks, joins on `sft_step`,
and takes p00 from a separate base/RL-metrics.json. Reusing it would silently apply
the wrong weights.

p00 (raw Qwen3-0.6B-Base) HAS a real RL run here: base-RL-metrics.json records
pre_rl 0.2633 -> post_rl_step_1000 0.4178. It is a 17x-leverage point in a linear
fit against the 20 SFT checkpoints, so it is returned only on include_p00=True and
every reported statistic is computed both ways.
"""
from __future__ import annotations
import json, os, re
from pathlib import Path

from config import G as D  # arm-scoped; see scripts/math_gsm/config.py


def step_of(d): return -1 if d == "p00" else int(re.search(r"ck(\d+)", d).group(1))


def _mean(bench: dict) -> float:
    """Unweighted mean over the benchmarks present, per this arm's own metrics files."""
    v = [b["value"] for b in bench.values()]
    return sum(v) / len(v)


def load_targets(include_p00: bool = False, meta: Path | None = None):
    """-> (doses, post_sft, post_rl).

    RL entries are joined to SFT checkpoints on `sft_step`; the RL key itself
    (`rl-...-ck11-s1`) carries a trailing RL-seed suffix the SFT key lacks, so a
    name join is not safe.
    """
    m = meta or (D / "meta")
    SF = json.loads((m / "SFT-metrics.json").read_text())
    RL = json.loads((m / "RL-metrics.json").read_text())

    post_sft, by_step = {}, {}
    for k, e in SF["held-out performance"].items():
        name = f"ck{e['step']}"
        post_sft[name] = _mean(e["benchmarks"])
        by_step[e["step"]] = name

    post_rl = {}
    for e in RL["held-out performance"].values():
        name = by_step.get(e["sft_step"])
        if name:
            post_rl[name] = _mean(e["benchmarks"])

    # p00 needs a GRPO run on the un-finetuned base. The 0.6B arm has one; the 1.7B arm
    # does not, so there the request is silently dropped rather than faked.
    if include_p00 and (m / "base-RL-metrics.json").exists():
        B = json.loads((m / "base-RL-metrics.json").read_text())
        post_sft["p00"] = B["pre_rl"]["unweighted_average"]
        post_rl["p00"] = B["post_rl_step_1000"]["unweighted_average"]

    doses = sorted(set(post_sft) & set(post_rl), key=step_of)
    return doses, post_sft, post_rl


def tokens_seen(meta: Path | None = None) -> dict:
    """Dose axis in SFT tokens rather than optimizer steps (manifest.json)."""
    m = meta or (D / "meta")
    return {f"ck{c['step']}": c["tokens_seen"]
            for c in json.loads((m / "manifest.json").read_text())["checkpoints"]}
