#!/usr/bin/env python
"""k-resolved uncertainty curves for every math-gsm dose -> gen/curves/<dose>.curve.json.

    PYTHONPATH=src python scripts/math_gsm/run_curves.py --jobs 8

Reported at k = 1,2,4,...,64 rather than only at k=64: GRPO trains on `num_generations`
samples per prompt (8 or 16), never 64, so a number quoted only at the top of the ladder
describes a regime that never occurs in training.

Runs one PROCESS per dose (not thread): the work is JSON-parsing the per-token entropy
sidecars, which is GIL-bound.

Separate from scripts/math_openr1/run_curves.py on purpose -- that one hardcodes the
openr1 data root and an --arm layout. `uncertainty_curve` itself is generic and shared.

UMPIRE columns stay None until the embedding pass (Phase 4) writes the npz sidecars;
the entropy columns do not need them.
"""
from __future__ import annotations

import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from config import G  # arm-scoped; see scripts/math_gsm/config.py
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

VARIANT = "full_with_prompt"


def one(dose: str, replicates: int, out_dir: str, gen: str) -> tuple[str, str]:
    from sft2rl.uncertainty import uncertainty_curve
    comp = f"{gen}/{dose}.json.completions.jsonl.gz"
    emb = Path(gen) / f"{dose}.json.embeddings.npz"
    try:
        c = uncertainty_curve(comp, embeddings_path=str(emb) if emb.exists() else None,
                              embedding_variant=VARIANT, replicates=replicates)
    except Exception as e:                                    # noqa: BLE001
        return dose, f"FAILED {type(e).__name__}: {e}"
    p = Path(out_dir) / f"{dose}.curve.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(c, indent=1))
    os.replace(tmp, p)
    return dose, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--replicates", type=int, default=8)
    ap.add_argument("--gen", default=str(G / "gen"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    gen = Path(args.gen)
    out = args.out or str(gen / "curves")
    os.makedirs(out, exist_ok=True)

    doses = sorted(p.name.split(".json")[0] for p in gen.glob("*.completions.jsonl.gz"))
    todo = [d for d in doses
            if args.overwrite or not (Path(out) / f"{d}.curve.json").exists()]
    print(f"{len(doses)} doses present, {len(todo)} to compute, {args.jobs} at a time")

    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(one, d, args.replicates, out, str(gen)): d for d in todo}
        for f in as_completed(futs):
            dose, status = f.result()
            done += 1
            print(f"  [{done}/{len(todo)}] {dose}: {status}", flush=True)
    print(f"curves -> {out}")


if __name__ == "__main__":
    main()
