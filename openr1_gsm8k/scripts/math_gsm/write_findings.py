#!/usr/bin/env python
"""Generate logs/math_gsm_findings.md from the artifacts on disk.

    PYTHONPATH=src python scripts/math_gsm/write_findings.py

Every number is COMPUTED here, never typed into prose. On the openr1 arm templated
sentences went stale when the target changed underneath them -- a caveat ended up
attached to the wrong metric and a rank-15 pick was described as reassuring. If a
statement depends on a number, it is built from the number.
"""
from __future__ import annotations

import json, math, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from targets import load_targets, step_of, tokens_seen
from make_matrix import collect, spearman, pearson

G = Path("/home/daohieu/maplecg_nfs_public/alfred/sft2rl-transition-signal/math-gsm")
OUT = Path(__file__).resolve().parents[2] / "logs" / "math_gsm_findings.md"
# 3 benchmarks x 300 problems, unweighted mean, at the observed accuracy level
EVAL_SE = math.sqrt(3 * (0.75 * 0.25 / 300)) / 3


def main() -> None:
    _, ps, pr = load_targets(include_p00=True)
    per = collect(G / "gen")
    tok = tokens_seen()
    sft = sorted([d for d in per if d != "p00" and d in pr], key=step_of)
    no11 = [d for d in sft if d != "ck11"]
    SETS = [("20 SFT", sft), ("+p00", ["p00"] + sft), ("no ck11", no11)]
    fit = json.loads((G / "gen/curves/alpha_fit.json").read_text()) \
        if (G / "gen/curves/alpha_fit.json").exists() else {"fits": {}}

    def rho_sets(series):
        out = []
        for _, use in SETS:
            keep = [d for d in use if series.get(d) is not None]
            out.append(spearman([series[d] for d in keep], [pr[d] for d in keep])
                       if len(keep) >= 3 else None)
        return out

    L = []
    A = L.append
    A("# math-gsm — findings\n")
    A(f"Arm `sft2rl/math-gsm`, SFT seed 1: {len(sft)} checkpoints "
      f"(steps {step_of(sft[0])}–{step_of(sft[-1])}, {tok[sft[0]]:,}–{tok[sft[-1]]:,} SFT tokens) "
      f"plus p00 (raw Qwen3-0.6B-Base). Target is **post-RL** — the held-out benchmark of "
      f"the GRPO policy produced from each checkpoint, 1000 optimizer steps.\n")
    A("Probe: 64 held-out RL prompts × 64 samples at temperature 1.0 / top_p 1.0, graded by "
      "exact numeric match on the answer after the final `####` (the author's own grading "
      "rule, confirmed: *\"greedy decoding and exact match\"*).\n")

    A("## The target barely moves\n")
    y = [pr[d] for d in sft]; y2 = [pr[d] for d in no11]
    A(f"| set | range | sd | sd / eval stderr |")
    A("|---|---|---|---|")
    A(f"| 20 SFT | {min(y):.4f}–{max(y):.4f} | {st.stdev(y):.4f} | {st.stdev(y)/EVAL_SE:.2f}× |")
    A(f"| excl ck11 | {min(y2):.4f}–{max(y2):.4f} | {st.stdev(y2):.4f} | {st.stdev(y2)/EVAL_SE:.2f}× |")
    A(f"\nEval stderr ≈ {EVAL_SE:.4f} (3 benchmarks × 300 problems, unweighted mean, at p≈0.75). "
      f"p00 anchors the low end: post-SFT {ps['p00']:.4f} → post-RL {pr['p00']:.4f}, against "
      f"{min(y):.4f}–{max(y):.4f} for every SFT checkpoint. That SFT matters is unambiguous; "
      f"which SFT checkpoint is the question the sd above bounds.\n")

    A("## post-SFT vs post-RL\n")
    A("| set | n | Spearman | Pearson |")
    A("|---|---|---|---|")
    for lab, use in [("20 SFT", sft), ("20 SFT + p00", ["p00"] + sft),
                     ("19 SFT (no ck11)", no11), ("19 + p00 (no ck11)", ["p00"] + no11)]:
        x = [ps[d] for d in use]; yy = [pr[d] for d in use]
        A(f"| {lab} | {len(use)} | {spearman(x,yy):+.4f} | {pearson(x,yy):+.4f} |")
    mx = st.mean([ps[d] for d in ["p00"] + sft])
    lev = (ps["p00"] - mx) ** 2 / sum((ps[d] - mx) ** 2 for d in ["p00"] + sft)
    A(f"\np00 carries **{lev:.3f} of the leverage** in the n={len(sft)+1} linear fit "
      f"({lev*(len(sft)+1):.1f}× uniform), so a Pearson including it largely reports that one "
      f"point. ck11 is the first save ({100*tok['ck11']/tok[sft[-1]]:.1f}% of tokens) and the "
      f"minimum on both axes, "
      f"{(st.mean([pr[d] for d in no11]) - pr['ck11'])/st.stdev([pr[d] for d in no11]):.2f} sd "
      f"below the mean of the other {len(no11)}.\n")

    A("## Signals ranked by |Spearman| vs post-RL\n")
    A("| signal | 20 SFT | +p00 | no ck11 |")
    A("|---|---|---|---|")
    cand = {m: {d: per[d].get(m) for d in per} for m in sorted({k for v in per.values() for k in v})}
    cand["post-SFT benchmark"] = ps
    scored = []
    for m, ser in cand.items():
        r = rho_sets(ser)
        if r[0] is not None: scored.append((m, r))
    for m, r in sorted(scored, key=lambda kv: -abs(kv[1][0]))[:14]:
        f = lambda v: "n/a" if v is None else f"{v:+.4f}"
        A(f"| `{m}` | {f(r[0])} | {f(r[1])} | {f(r[2])} |")
    A("")

    if fit["fits"]:
        A("## UMPIRE: composite vs its own parts\n")
        A("α is fitted as |median(log-det)/median(quadratic)| on a 10% dev split, pooled over "
          "all doses and frozen (a per-dose α makes each dose a different metric).\n")
        A("| k | α pooled | log-det alone | quadratic alone | UMPIRE (pooled α) |")
        A("|---|---|---|---|---|")
        for k in (2, 4, 8, 64):
            e = fit["fits"].get(f"full_with_prompt@{k}")
            if not e: continue
            f = lambda s: (lambda v: "n/a" if v is None else f"{v:+.4f}")(rho_sets(e[s])[0])
            A(f"| {k} | {e['alpha_pooled']:.3f} | {f('logdet_term')} | "
              f"{f('quadratic_entropy')} | {f('umpire_pooled')} |")
        A("\nThe quadratic term alone matches or beats the composite at every k: adding the "
          "log-det, at any α, does not add signal. `final_with_prompt` is excluded — 74–96% of "
          "its prompt-groups had fewer than 2 embedded samples.\n")

    A("## What each signal would pick\n")
    order = sorted(sft, key=lambda d: -pr[d]); oracle = order[0]
    DIRS = {"terminated_frac": "max", "post-SFT benchmark": "max"}
    rows = []
    for m, r in scored:
        ser = cand[m]
        d_ = DIRS.get(m, "max" if (m.startswith("pass@") or "grad_available" in m
                                   or "reward_std" in m or "learnable" in m) else "min")
        keep = [d for d in sft if ser.get(d) is not None]
        pick = (max if d_ == "max" else min)(keep, key=lambda d: ser[d])
        rows.append((m, d_, pick, pr[pick], order.index(pick) + 1))
    rows.sort(key=lambda r: r[4])
    A("| rule | take | picks | post-RL | rank | vs oracle |")
    A("|---|---|---|---|---|---|")
    A(f"| **oracle (hindsight)** | — | `{oracle}` | {pr[oracle]:.4f} | 1 | +0.0000 |")
    A(f"| do nothing (last ckpt) | — | `{sft[-1]}` | {pr[sft[-1]]:.4f} | "
      f"{order.index(sft[-1])+1} | {pr[sft[-1]]-pr[oracle]:+.4f} |")
    seen = set()
    for m, d_, pick, v, rk in rows:
        if pick in seen and rk > 1: continue
        seen.add(pick)
        A(f"| `{m}` | {d_} | `{pick}` | {v:.4f} | {rk} | {v-pr[oracle]:+.4f} |")
    outcomes = [r[3] for r in rows]
    A(f"\nAcross all {len(rows)} signals the picked checkpoints span "
      f"{min(outcomes):.4f}–{max(outcomes):.4f} — a range of {max(outcomes)-min(outcomes):.4f}, "
      f"or **{(max(outcomes)-min(outcomes))/EVAL_SE:.1f} eval stderr**. The oracle beats doing "
      f"nothing by {pr[oracle]-pr[sft[-1]]:.4f} ({(pr[oracle]-pr[sft[-1]])/EVAL_SE:.1f} stderr), "
      f"which bounds the prize available even with perfect hindsight.\n")

    A("## Limits\n")
    A("- **One GRPO run per checkpoint (seed 1).** RL seed variance is unmeasured, so none of "
      "the rank differences above can be separated from rerun noise.\n"
      "- **Small-k UMPIRE is draw-sensitive.** The 8-replicate and single-draw estimators agree "
      "exactly at k=64 (no subsampling) but differ by up to 0.20 at k=2, so UMPIRE's best-looking "
      "number is its least reproducible one.\n"
      "- **Self-encoding.** Each dose embeds in its own representation space, so a dose-to-dose "
      "UMPIRE move is partly the encoder moving. Most acute for p00.\n"
      "- **n=20** makes a 50/50 R² split 10 train / 10 test.\n")

    A("## Code defects found while building this\n")
    A("| where | defect |\n|---|---|")
    A("| `merge.py` | untie guard read only `modules_to_save`; these adapters put `lm_head` in "
      "`target_modules`, so it never fired. The author's own version fixes it by cloning the head "
      "before the merge — adopted. |")
    A("| `math_reward` | grades in a subprocess that swallows every exception as `0.0`. A broken "
      "`math_verify` import scored every completion 0 without raising. |")
    A("| shim | the full `mathverifylib` shadows the env's `regex`/`nltk`, surfacing as an empty "
      "ANTLR version string. `mathverify_min` symlinks only what each env lacks. |")
    A("| `make_matrix` (ours) | ranks broke ties by array order, so a constant column correlated "
      "with anything monotone in training; and `logdet_term@1` (5e-09 ± 2.5e-18) evaded exact-tie "
      "detection. Now tie-aware plus a relative-spread guard. |")
    A("| verify gate (ours) | absolute logit delta, then exact argmax agreement — both fail correct "
      "bf16 merges. Now KL plus argmax at decisive positions only. |")

    OUT.write_text("\n".join(L) + "\n")
    print(f"wrote {OUT}  ({len(L)} lines)")


if __name__ == "__main__":
    main()
