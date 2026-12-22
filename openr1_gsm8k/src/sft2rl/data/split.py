"""Stratified 90/10 train/val split of the filtered Tulu-3 mixture.

Run once. The split is stratified by `source` and uses a fixed seed, so all
training seeds share an identical val set. Outputs HF `datasets` on disk plus a
JSON of per-source counts.

Usage:
    python -m sft2rl.data.split --config configs/sft/base.yaml
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random

from datasets import load_dataset
from sklearn.model_selection import train_test_split

from ..config import load_config


def _equal_allocation_split(sources, val_per_source, seed):
    """Hold out exactly `val_per_source` indices per source (rest -> train)."""
    by_source: dict[str, list[int]] = {}
    for i, s in enumerate(sources):
        by_source.setdefault(s, []).append(i)
    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for s, idxs in by_source.items():
        idxs = idxs[:]  # copy
        rng.shuffle(idxs)
        n_val = min(val_per_source, len(idxs))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return train_idx, val_idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    files = sorted(glob.glob(os.path.join(cfg.data.parquet_dir, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files in {cfg.data.parquet_dir}")
    print(f"Loading {len(files)} parquet shards from {cfg.data.parquet_dir}")
    ds = load_dataset("parquet", data_files=files, split="train")
    print(f"Loaded {len(ds):,} examples")

    sources = ds[cfg.data.source_column]
    if cfg.data.val_per_source and cfg.data.val_per_source > 0:
        print(f"Equal-allocation split: {cfg.data.val_per_source} val/source")
        train_idx, val_idx = _equal_allocation_split(
            sources, cfg.data.val_per_source, cfg.data.split_seed
        )
    else:
        print(f"Proportional stratified split: val_fraction={cfg.data.val_fraction}")
        idx = list(range(len(ds)))
        train_idx, val_idx = train_test_split(
            idx,
            test_size=cfg.data.val_fraction,
            random_state=cfg.data.split_seed,
            stratify=sources,
            shuffle=True,
        )
    train_ds = ds.select(sorted(train_idx))
    val_ds = ds.select(sorted(val_idx))

    os.makedirs(cfg.data.splits_dir, exist_ok=True)
    train_path = os.path.join(cfg.data.splits_dir, "train")
    val_path = os.path.join(cfg.data.splits_dir, "val")
    train_ds.save_to_disk(train_path)
    val_ds.save_to_disk(val_path)

    # Per-source counts for sanity-checking the stratification.
    def counts(d):
        c: dict[str, int] = {}
        for s in d[cfg.data.source_column]:
            c[s] = c.get(s, 0) + 1
        return dict(sorted(c.items(), key=lambda kv: -kv[1]))

    stats = {
        "total": len(ds),
        "train": len(train_ds),
        "val": len(val_ds),
        "val_fraction": cfg.data.val_fraction,
        "split_seed": cfg.data.split_seed,
        "train_per_source": counts(train_ds),
        "val_per_source": counts(val_ds),
    }
    with open(os.path.join(cfg.data.splits_dir, "split_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"train={len(train_ds):,}  val={len(val_ds):,}")
    print(f"Saved to {cfg.data.splits_dir}")


if __name__ == "__main__":
    main()
