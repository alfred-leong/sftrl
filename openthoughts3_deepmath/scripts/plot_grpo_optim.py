# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Optimisation diagnostics of grpo_deepmath_dapo runs, overlaid: the objective, gradient norm, KL, entropy proxy,
importance weights and clipping, per step (raw thin, --smooth moving average thick).

grpo_deepmath_dapo.sh trains with bypass-mode REINFORCE (token-level importance weight pi_train / pi_rollout,
threshold 1e9, i.e. untruncated), one update per step, no PPO ratio clip, no KL loss or KL reward, entropy_coeff 0.
So:
  KL       actor/ppo_kl (= actor/rollout_corr/kl) is the vLLM-rollout vs FSDP-training policy mismatch per token,
           not the drift from the SFT start; nothing logs that.
  entropy  not logged (coefficient 0); actor/rollout_corr/training_log_ppl, the training policy's mean NLL of the
           sampled tokens, is the proxy (sampled at T=0.7, so it under-reads the T=1 entropy).
  clipping no ratio clip exists; what can clip: gradient-norm clip at 5 (plotted with its limit), the importance
           weights (untruncated: their max/min shown), responses cut at the 32k cap (response_length/clip_ratio).

    uv run scripts/plot_grpo_optim.py <run dir>=<label> ... [--smooth 5] --out x.png
"""

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_grpo_metrics import load  # noqa: E402

# (title, [(key, linestyle, suffix)], scale, hline)
PANELS = [
    ("Objective: actor/pg_loss (REINFORCE, token-mean)", [("actor/pg_loss", "-", "")], 1, None),
    ("Gradient norm (clip at 5.0 never reached)", [("actor/grad_norm", "-", "")], 1, None),
    ("KL rollout (vLLM) vs training policy, per token\n(= actor/ppo_kl; no KL to the SFT start is logged)",
     [("actor/rollout_corr/kl", "-", "")], 1, None),
    ("Entropy proxy: training policy's mean NLL of sampled tokens", [("actor/rollout_corr/training_log_ppl", "-", "")], 1, None),
    ("Token importance weight (untruncated): max (solid), min (dotted)",
     [("actor/rollout_corr/rollout_is_max", "-", "max"), ("actor/rollout_corr/rollout_is_min", ":", "min")], 1, 1.0),
    ("Token importance weight std", [("actor/rollout_corr/rollout_is_std", "-", "")], 1, None),
    ("Responses cut at the 32k cap (%)", [("response_length/clip_ratio", "-", "")], 100, None),
    ("Mean token advantage (negative: wrong answers are longer)", [("critic/advantages/mean", "-", "")], 1, 0.0),
]


def rolling(xs, ys, w):
    out = []
    for i in range(len(ys)):
        win = ys[max(0, i - w + 1): i + 1]
        out.append(sum(win) / len(win))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="<run dir with metrics_*.jsonl>=<label>")
    p.add_argument("--smooth", type=int, default=5)
    p.add_argument("--title", default="GRPO optimisation diagnostics")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    runs = []
    for spec in args.runs:
        path, label = spec.split("=", 1)
        rows = {}
        for f in sorted(glob.glob(f"{path}/metrics_*.jsonl")):
            rows.update(load(Path(f)))
        runs.append((label, dict(sorted(rows.items()))))

    fig, axes = plt.subplots(4, 2, figsize=(14, 16), sharex=True)
    fig.suptitle(args.title, fontsize=13)
    for ax, (title, series, scale, hline) in zip(axes.flat, PANELS):
        for i, (label, rows) in enumerate(runs):
            color = f"C{i}"
            for key, ls, suffix in series:
                pts = [(s, d[key] * scale) for s, d in rows.items() if key in d]
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, ys, ls, color=color, lw=0.6, alpha=0.3)
                sm = rolling(xs, ys, args.smooth)
                ax.plot(xs, sm, ls, color=color, lw=2,
                        label=f"{label}{' ' + suffix if suffix else ''} (end {sm[-1]:.4g})" if ls == "-" or len(series) == 1 else None)
        if hline is not None:
            ax.axhline(hline, color="gray", lw=0.8, ls="--")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("GRPO step")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
