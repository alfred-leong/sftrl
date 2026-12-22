# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""
Plot an SFT run's validation loss and its checkpoints' eval scores against training step.

    uv run scripts/plot_eval_vs_steps.py Qwen3-4B                    # -> eval_analysis/sft/Qwen3-4B_eval_vs_steps.png
    uv run scripts/plot_eval_vs_steps.py Qwen3-8B-Base --out /tmp/x.png
    uv run scripts/plot_eval_vs_steps.py Qwen3-4B-Base --run Qwen3-4B-Base-sft10k_ep1 \
        --ckpt-root checkpoints/sft_10k_ep1 --steps-per-epoch 78      # a run with its own CKPT_ROOT

Reads
  checkpoints/sft/<model>/metrics_*.jsonl     (latest file) for val/loss and val/loss_<domain>, or
                                              the tracked copy training_metrics/sft/<model>/ if none
  eval_results/<model>-sft-step<N>/**/results_*.json   eval.sh results of the SFT checkpoints
  eval_results/<model>/**/results_*.json               the untrained model, the curves' step 0 point
(or the same files under eval_results_summary/, scripts/slim_eval_results.py's committed copies,
when eval_results/ does not exist or --results-dir says so)
and writes one PNG with three panels sharing the step axis:
  1. mean accuracy over the six benchmarks (AIME24, AIME25, AMC23, MATH500, GPQADiamond,
     LiveCodeBenchv5), equal weights, and over the four math ones (AIME24, AIME25, AMC23, MATH500)
  2. each benchmark's accuracy
  3. val/loss, overall and per domain (left out when there is no metrics file, e.g. for a run
     trained on another machine)
Dashed vertical lines mark epoch boundaries (--steps-per-epoch, default 3125).
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = {  # name -> (results key, accuracy field)
    "AIME24": ("AIME24", "accuracy_avg"),
    "AIME25": ("AIME25", "accuracy_avg"),
    "AMC23": ("AMC23", "accuracy_avg"),
    "MATH500": ("MATH500", "accuracy"),
    "GPQADiamond": ("GPQADiamond", "accuracy_avg"),
    "LiveCodeBenchv5": ("LiveCodeBenchv5", "accuracy_avg"),
}
MATH4 = ["AIME24", "AIME25", "AMC23", "MATH500"]


def load_val_loss(model: str, ckpt_root: Path = ROOT / "checkpoints"):
    files = sorted(glob.glob(str(ckpt_root / "sft" / model / "metrics_*.jsonl")))
    files = files or sorted(glob.glob(str(ROOT / "training_metrics/sft" / model / "metrics_*.jsonl")))
    if not files:
        return None, {}
    rows = {}
    with open(files[-1]) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # half-written last line
            data = rec.get("data", {})
            if "val/loss" in data:
                rows[rec["step"]] = {k.removeprefix("val/"): v for k, v in data.items() if k.startswith("val/")}
    return files[-1], dict(sorted(rows.items()))


def load_eval(model: str, results_dir: Path, run: str | None = None):
    run = run or f"{model}-sft"  # eval results prefix: <run>-step<N>
    scores = {}  # step -> {benchmark: accuracy}
    for d in glob.glob(str(results_dir / f"{run}-step*")) + [str(results_dir / model)]:
        files = glob.glob(f"{d}/**/results_*.json", recursive=True)
        if not files:
            continue
        m = re.fullmatch(rf"{re.escape(run)}-step(\d+)", Path(d).name)
        if not m and Path(d).name != model:
            continue  # e.g. <model>-sft-step<N>-local, a re-eval under another name
        step = int(m.group(1)) if m else 0
        # eval.sh writes one results file per run, so a checkpoint evaluated in several runs (e.g. the
        # math tasks, then GPQADiamond + LiveCodeBenchv5) has several; merge them, newest run last.
        res = {}
        for f in sorted(files, key=lambda f: Path(f).name):
            res.update(json.load(open(f))["results"])
        scores[step] = {name: res[key][field] for name, (key, field) in BENCHMARKS.items() if key in res}
    return dict(sorted(scores.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--steps-per-epoch", type=int, default=3125)
    p.add_argument("--out", type=Path)
    p.add_argument("--results-dir", type=Path, help="default: eval_results/, or eval_results_summary/ if that is missing")
    p.add_argument("--run", help="eval results prefix, <run>-step<N> (default <model>-sft), e.g. Qwen3-4B-Base-sft10k_ep1")
    p.add_argument("--ckpt-root", type=Path, default=ROOT / "checkpoints", help="CKPT_ROOT the run trained under (val loss from <ckpt-root>/sft/<model>)")
    args = p.parse_args()
    title = args.run or args.model
    out = args.out or ROOT / "eval_analysis" / "sft" / f"{title}_eval_vs_steps.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    metrics_file, val = load_val_loss(args.model, args.ckpt_root)
    results_dir = args.results_dir or ROOT / ("eval_results" if (ROOT / "eval_results").is_dir() else "eval_results_summary")
    evals = load_eval(args.model, results_dir, args.run)
    if not evals:
        sys.exit(f"no eval results under {results_dir}/{args.model}*")
    steps = list(evals)
    has_untrained = 0 in evals
    max_step = max(max(val, default=0), max(steps))
    epoch_lines = list(range(args.steps_per_epoch, max_step + 1, args.steps_per_epoch))

    if val:
        fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        fig.suptitle(f"{title}: SFT eval accuracy and validation loss vs training step", fontsize=13)
    else:
        print(f"no metrics file under checkpoints/sft/{args.model} or training_metrics/sft/{args.model}: plotting without the val loss panel")
        fig, axes = plt.subplots(2, 1, figsize=(10, 8.5), sharex=True)
        fig.suptitle(f"{title}: SFT eval accuracy vs training step", fontsize=13)
        axes = [*axes, None]

    # 3. validation loss
    ax = axes[2]
    for key, style in [("loss", dict(color="k", lw=2)), ("loss_math", {}), ("loss_code", {}), ("loss_science", {})] if val else []:
        xs = [s for s in val if key in val[s]]
        if xs:
            label = "overall" if key == "loss" else key.removeprefix("loss_")
            ax.plot(xs, [val[s][key] for s in xs], label=f"{label} ({val[xs[-1]][key]:.3f} at {xs[-1]})", **style)
    if val:
        ax.set_ylabel("val/loss")
        vs = list(val)
        ax.set_title(f"Validation loss (every {vs[1] - vs[0] if len(vs) > 1 else '?'} steps)", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    # 1. mean accuracy
    ax = axes[0]
    # Only checkpoints with all six results get a mean; a partial mean is not comparable.
    means = {s: 100 * sum(evals[s].values()) / len(evals[s]) for s in steps if len(evals[s]) == len(BENCHMARKS)}
    ax.plot(list(means), list(means.values()), "o-", color="C3", lw=2, label="mean of 6 benchmarks")
    for s, m in means.items():
        ax.annotate(f"{m:.1f}", (s, m), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)  # below: the math4 line above it is usually higher
    if has_untrained and 0 in means:
        ax.plot([0], [means[0]], "o", mfc="white", color="C3", label=f"step 0 = untrained {args.model}")
    math_means = {s: 100 * sum(evals[s][n] for n in MATH4) / len(MATH4) for s in steps if all(n in evals[s] for n in MATH4)}
    ax.plot(list(math_means), list(math_means.values()), "s-", color="C0", lw=2, label="mean of 4 math benchmarks")
    for s, m in math_means.items():
        ax.annotate(f"{m:.1f}", (s, m), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    if has_untrained and 0 in math_means:
        ax.plot([0], [math_means[0]], "s", mfc="white", color="C0")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Mean eval accuracy", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # 2. per benchmark
    ax = axes[1]
    for i, name in enumerate(BENCHMARKS):
        xs = [s for s in steps if name in evals[s]]
        if not xs:
            continue
        ax.plot(xs, [100 * evals[s][name] for s in xs], "o-", color=f"C{i}", label=f"{name} ({100 * evals[xs[-1]][name]:.1f} at {xs[-1]})")
        if has_untrained and name in evals[0]:
            ax.plot([0], [100 * evals[0][name]], "o", mfc="white", color=f"C{i}")
    ax.set_ylabel("accuracy (%)")
    (axes[2] or ax).set_xlabel("training step" + ("  (hollow marker at step 0: untrained model)" if has_untrained else ""))
    ax.set_title("Per-benchmark accuracy", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    axes = [a for a in axes if a is not None]
    for ax in axes:
        for e in epoch_lines:
            ax.axvline(e, color="gray", ls="--", lw=0.8)
    axes[0].set_xlim(left=-max_step / 125)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    if val:
        print(f"val loss from {Path(metrics_file).resolve().relative_to(ROOT)}: {len(val)} points")
    print(f"eval steps: {steps}")
    for s in steps:
        mean = f"{means[s]:5.1f}" if s in means else "  n/a"
        m4 = f"{math_means[s]:5.1f}" if s in math_means else "  n/a"
        print(f"  step {s:>5}: mean {mean}  math4 {m4}  " + "  ".join(f"{n} {100 * v:5.1f}" for n, v in evals[s].items()))


if __name__ == "__main__":
    main()
