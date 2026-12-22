"""Phase 0: per-checkpoint targets + the with/without {p00, ck11} correlation grid.

No GPU. Reads only the staged metrics JSONs; nothing here depends on generation.
"""
from __future__ import annotations
import csv, math, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from targets import load_targets, tokens_seen, step_of

OUT = Path(__file__).resolve().parents[2] / "results_updated"


def _rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
    for p, i in enumerate(o): r[i] = p
    return r


def pearson(a, b):
    ma, mb = st.mean(a), st.mean(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    return num / math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))


def spearman(a, b): return pearson(_rank(a), _rank(b))


def leverage(x, xi):
    mx = st.mean(x)
    return (xi - mx) ** 2 / sum((v - mx) ** 2 for v in x)


def main():
    doses, ps, pr = load_targets(include_p00=True)
    tok = tokens_seen()
    OUT.mkdir(exist_ok=True)
    with open(OUT / "math_gsm_targets.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dose", "sft_step", "tokens_seen", "post_sft", "post_rl"])
        for d in doses:
            w.writerow([d, step_of(d), tok.get(d, ""), f"{ps[d]:.6f}", f"{pr[d]:.6f}"])
    print(f"wrote {OUT/'math_gsm_targets.csv'}  ({len(doses)} rows incl p00)")

    sft = [d for d in doses if d != "p00"]
    print(f"\n{'set':26}{'n':>4}{'Spearman':>11}{'Pearson':>10}"
          f"{'sd(post_rl)':>13}{'p00 leverage':>14}")
    print("-" * 78)
    for lab, use in [("20 SFT", sft), ("20 SFT + p00", ["p00"] + sft),
                     ("19 SFT (no ck11)", [d for d in sft if d != "ck11"]),
                     ("19 SFT + p00 (no ck11)", ["p00"] + [d for d in sft if d != "ck11"])]:
        x = [ps[d] for d in use]; y = [pr[d] for d in use]
        lev = f"{leverage(x, ps['p00']):.3f}" if "p00" in use else "-"
        print(f"{lab:26}{len(use):>4}{spearman(x, y):>+11.4f}{pearson(x, y):>+10.4f}"
              f"{st.stdev(y):>13.4f}{lev:>14}")


if __name__ == "__main__":
    main()
