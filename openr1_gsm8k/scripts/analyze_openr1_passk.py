"""Assemble the Study E pass@k table: dose x metric (and arm x dose once more arms land).

Reads eval/openr1/passk/*.json (written by run_openr1_passk.sh) and prints the SFT-axis
panel, then writes summary.{txt,json} beside them.

Alongside pass@k it carries the Study-D §E stop-signal metrics that come free from the
same 10k generations -- mean_reward_std (the best cross-domain predictor of post-RL in
Study D), the learnable band, and the termination fraction -- so the "when to stop SFT"
question can be asked of this study without re-running anything.

    python scripts/analyze_openr1_passk.py [--arms bs128]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from sft2rl.passk_math import group_metrics  # noqa: E402

ROOT = "/external2/alfred/sft2rl-transition-signal"
PASSK = os.path.join(ROOT, "eval", "openr1", "passk")
DOSES = ["p00", "p20", "p40", "p60", "p80", "p100"]
# The group sizes worth reading. k=8 is GRPO's actual num_generations; k=100 is the
# full probe. Everything between shows how fast the signal saturates in k.
REPORT_KS = [8, 16, 32, 64, 100]


def by_k(r: dict) -> dict:
    """The k-resolved panel, recomputed from correct_counts if the run predates it.

    correct_counts is stored in every probe JSON, and group_metrics is exact rather
    than resampled, so a re-derived panel is identical to a stored one -- no GPU
    re-run is ever needed to add a k.
    """
    if r.get("by_k"):
        return r["by_k"]
    counts = r.get("correct_counts")
    if not counts:
        return {}
    return group_metrics(counts, r["n_samples_each"])


def load(passk_dir: str, arm: str, dose: str):
    # p00 is the raw base: arm-independent, stored unqualified.
    name = "p00.json" if dose == "p00" else f"{arm}-{dose}.json"
    path = os.path.join(passk_dir, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None,
                    help="default: every arm with at least one result file")
    ap.add_argument("--passk_dir", default=PASSK)
    args = ap.parse_args()
    passk_dir = args.passk_dir

    arms = args.arms
    if not arms:
        found = set()
        for p in glob.glob(os.path.join(passk_dir, "*-p*.json")):
            base = os.path.basename(p)
            if base != "p00.json":
                found.add(base.split("-")[0])
        arms = sorted(found)
    if not arms:
        raise SystemExit(f"no pass@k results under {passk_dir}")

    lines, out = [], {}
    for arm in arms:
        rows = [(d, load(passk_dir, arm, d)) for d in DOSES]
        present = [(d, r) for d, r in rows if r]
        if not present:
            continue
        ks = sorted((int(k) for k in present[0][1]["pass_at_k"]), key=int)
        hdr = (f"{'dose':>5s} " + " ".join(f"p@{k:<4d}" for k in ks)
               + f" | {'rstd':>6s} {'learn':>6s} {'grad':>6s} {'term':>6s} "
                 f"{'nll':>6s} {'n':>4s}")
        lines += [f"\n=== arm {arm} — pass@k on the frozen 100 DAPO prompts ===", hdr,
                  "-" * len(hdr)]
        out[arm] = {}
        for d, r in rows:
            if not r:
                lines.append(f"{d:>5s} " + "  —  " * len(ks))
                continue
            pk = r["pass_at_k"]
            # A run predating the first-generation NLL has no such key; print KEY? in
            # that column rather than a blank that reads like a measured zero.
            nll = r.get("first_gen_nll")
            nll_s = f"{nll:6.3f}" if isinstance(nll, (int, float)) else " KEY? "
            lines.append(
                f"{d:>5s} " + " ".join(f"{pk[str(k)]:.3f} " for k in ks)
                + f"| {r['mean_reward_std']:6.3f} {r['learnable_band_frac']:6.3f} "
                  f"{r['grad_available_frac']:6.3f} {r['terminated_frac']:6.3f} "
                  f"{nll_s} {r['n_prompts']:4d}")
            out[arm][d] = {
                "pass_at_k": pk,
                "mean_reward_std": r["mean_reward_std"],
                "learnable_band_frac": r["learnable_band_frac"],
                "grad_available_frac": r["grad_available_frac"],
                "terminated_frac": r["terminated_frac"],
                "prompt_pass_rate": r["prompt_pass_rate"],
                "first_gen_nll": nll,
                "first_gen_nll_token_weighted": r.get("first_gen_nll_token_weighted"),
                "first_gen_ppl": r.get("first_gen_ppl"),
                "first_gen_mean_len": r.get("first_gen_mean_len"),
                "by_k": by_k(r),
                "n_prompts": r["n_prompts"],
                "n_samples_each": r["n_samples_each"],
            }
        # Dose x k panel: the same n samples re-read at each GRPO group size.
        for metric, label in (("mean_reward_std", "rstd"),
                              ("grad_available_frac", "grad")):
            ks_present = sorted({int(k) for _, r in present for k in by_k(r)})
            ks_show = [k for k in REPORT_KS if k in ks_present]
            if not ks_show:
                continue
            h = f"{'dose':>5s} " + " ".join(f"{label}@{k:<4d}" for k in ks_show)
            lines += [f"\n--- {label} by GRPO group size k (same {present[0][1]['n_samples_each']} "
                      f"samples, exact) ---", h, "-" * len(h)]
            for d, r in rows:
                bk = by_k(r) if r else {}
                if not bk:
                    lines.append(f"{d:>5s} " + "".join(f"{'  —  ':>10s}" for _ in ks_show))
                    continue
                lines.append(f"{d:>5s} " + " ".join(
                    f"{bk[str(k)][metric]:.3f}    " for k in ks_show))

        lines.append(
            "\nrstd  = mean within-prompt reward std (GRPO's fuel; Study D's best "
            "cross-domain\n        predictor of post-RL)\n"
            "learn = fraction of prompts with 0 < pass rate < 1 (the GRPO-addressable set)\n"
            "grad  = fraction of prompts whose group has std > 0 (non-zero advantage)\n"
            "term  = fraction of completions that emitted EOS rather than hitting the cap\n"
            "\nThe rstd/grad columns in the top table are at k=n (all 100 samples). GRPO\n"
            "trains at num_generations=8, so the k=8 row of the panels below is the one\n"
            "that describes the regime it actually runs in -- the std of 8 draws is\n"
            "systematically smaller than the std of 100. pass@k, rstd@k and grad@k are\n"
            "exact hypergeometric expectations over k-subsets, not resampled.\n"
            "nll   = mean per-token NLL of each prompt's FIRST generation, averaged over\n"
            "        prompts (self-perplexity at the RL sampling temperature; DAPO has no\n"
            "        reference CoT to score against). Lower = more confident in its own\n"
            "        output, which is NOT the same as more correct -- read it next to p@1.")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(passk_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(passk_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWROTE {passk_dir}/summary.{{txt,json}}")


if __name__ == "__main__":
    main()
