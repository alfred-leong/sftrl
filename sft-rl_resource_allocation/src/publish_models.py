"""Publish every evaluated checkpoint (Hugging Face format) to a shared, world-readable NFS folder.

    python src/publish_models.py [--dest /nfs_public/alfred/sft2rl-transition-signal/resource_allocation_models]

Files are hard-linked (same filesystem: no extra space, and the shared copy survives deletion of the
original run directory), then made world-readable. Layout:

    <dest>/base/<model dir>                       start points (models/*), see README "Models"
    <dest>/<EXP>/sft/<run>/<label>/               SFT checkpoints (best, final, epoch_*, milestone_*)
    <dest>/<EXP>/rl/<run>/<label>/                GRPO checkpoints (step_*)
    <dest>/data/{splits,rl,raw}/                  the data splits and downloads used by every run (see README "Data")
    <dest>/MANIFEST.tsv                           one row per checkpoint: spend, step, scores, source path

Source = runs/**/eval_index.json (the checkpoints that were evaluated); superseded and smoke runs are
skipped. Scores in the manifest come from eval_results/<EXP>/<tag>/summary.json (temp 0.6, top_p 0.95).
Re-running is idempotent (existing links are kept).
"""
from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_MODELS = ["Qwen3-1.7B-Base", "Qwen3-1.7B-Base-init", "Qwen3-4B-Base", "Qwen3-4B-Base-init",
               "Llama-3.2-3B", "Llama-3.2-3B-plain"]
METRICS = [("val", "mean@8"), ("val", "pass@8"), ("math500", "mean@4"), ("aime24", "mean@16"),
           ("aime25", "mean@16"), ("amc23", "mean@16")]


def link_tree(src: Path, dst: Path) -> int:
    n = 0
    for dirpath, _, files in os.walk(src):
        d = dst / Path(dirpath).relative_to(src)
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o755)
        for f in files:
            s, t = Path(dirpath) / f, d / f
            os.chmod(s, os.stat(s).st_mode | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            if not t.exists():
                os.link(s, t)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="/nfs_public/alfred/sft2rl-transition-signal/resource_allocation_models")
    a = ap.parse_args()
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    os.chmod(dest, 0o755)
    rows = []
    for m in BASE_MODELS:
        if (ROOT / "models" / m).is_dir():
            link_tree(ROOT / "models" / m, dest / "base" / m)
            rows.append({"exp": "base", "stage": "base", "run": m, "label": "", "tag": "", "step": "", "epoch": "",
                         "cum_usd": 0, "rel_path": f"base/{m}", "source": str(ROOT / "models" / m)})
    os.chmod(dest / "base", 0o755)
    # data: splits (val / pool in purchase order), GRPO prompt files, pinned raw downloads (benchmarks + Openr1-Math)
    for sub in ("data/splits", "data/rl", "data/raw"):
        if (ROOT / sub).is_dir():
            link_tree(ROOT / sub, dest / sub)
    seen = set()
    for idx in sorted(ROOT.glob("runs/*/*/*/eval_index.json")):
        exp, stage, run = idx.parts[-4:-1]
        if exp.startswith("_") or "_superseded" in str(idx) or stage not in ("sft", "rl"):
            continue
        for e in json.load(open(idx)):
            src = Path(e["path"])
            if e["tag"] == "base" or (ROOT / "models") in src.parents or str(src) in seen:
                continue
            seen.add(str(src))
            rel = f"{exp}/{stage}/{run}/{e['label']}"
            link_tree(src, dest / rel)
            summ = ROOT / "eval_results" / exp / e["tag"] / "summary.json"
            sets = json.load(open(summ))["sets"] if summ.exists() else {}
            row = {"exp": exp, "stage": stage, "run": run, "label": e["label"], "tag": e["tag"],
                   "step": e.get("step", ""), "epoch": e.get("epoch", ""), "cum_usd": round(e["cum_usd"], 2),
                   "rel_path": rel, "source": str(src)}
            for s, k in METRICS:
                v = sets.get(s, {}).get(k)
                row[f"{s}_{k}"] = "" if v is None else round(v, 4)
            rows.append(row)
    for p in dest.rglob("*"):
        if p.is_dir():
            os.chmod(p, 0o755)
    cols = ["exp", "stage", "run", "label", "tag", "step", "epoch", "cum_usd"] + [f"{s}_{k}" for s, k in METRICS] + ["rel_path", "source"]
    with open(dest / "MANIFEST.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    os.chmod(dest / "MANIFEST.tsv", 0o644)
    print(f"{len(rows)} models -> {dest}")


if __name__ == "__main__":
    main()
