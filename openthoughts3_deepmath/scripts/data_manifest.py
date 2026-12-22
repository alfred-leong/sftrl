"""
Fingerprint the prepared data, to check that a rebuild reproduces this study's split exactly.

For each split file: row count and sha256 of its ot3_index column (original row ids, in file
order). For the GRPO set: sha256 over (ot3_index, reference answer) per prompt. For the DeepMath
sets: sha256 over (index, difficulty, reference answer, prompt) per row, in file order.
(scripts/grpo_order.py fingerprints the order GRPO reads the DeepMath 20K set in.)

    python scripts/data_manifest.py           # compare data/ against data_manifest.json
    python scripts/data_manifest.py --write   # (re)write data_manifest.json
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data_manifest.json"
SPLITS = {
    "validation": "data/validation/validation.parquet",
    "sft": "data/sft/sft.parquet",
    "rl_or_opd": "data/rl_or_opd/rl_or_opd.parquet",
    "extra_openthoughts": "data/extra_openthoughts/extra_openthoughts.parquet",
}
GRPO = "data/rl_or_opd/grpo_math.parquet"
DEEPMATH = {
    "grpo_deepmath": "data/deepmath/grpo_deepmath.parquet",
    "grpo_deepmath_20k": "data/deepmath/grpo_deepmath_20k.parquet",
}


def deepmath_fingerprint(path: Path) -> dict:
    t = pq.read_table(path, columns=["prompt", "reward_model", "extra_info"]).to_pylist()
    h = hashlib.sha256()
    for r in t:
        e = r["extra_info"]
        h.update(f"{e['index']}\t{e['difficulty']}\t{r['reward_model']['ground_truth']}\t{r['prompt'][0]['content']}\n".encode())
    return {"rows": len(t), "row_sha256": h.hexdigest()}


def fingerprint() -> dict:
    out = {}
    for name, rel in SPLITS.items():
        idx = pq.read_table(ROOT / rel, columns=["ot3_index"]).column("ot3_index").to_numpy()
        out[name] = {"rows": int(len(idx)), "ot3_index_sha256": hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()}
    t = pq.read_table(ROOT / GRPO, columns=["reward_model", "extra_info"]).to_pylist()
    h = hashlib.sha256()
    for r in t:
        h.update(f"{r['extra_info']['ot3_index']}\t{r['reward_model']['ground_truth']}\n".encode())
    out["grpo_math"] = {"rows": len(t), "index_answer_sha256": h.hexdigest()}
    for name, rel in DEEPMATH.items():
        out[name] = deepmath_fingerprint(ROOT / rel)
    return out


def main():
    got = fingerprint()
    if "--write" in sys.argv:
        # Keep entries other scripts own (scripts/grpo_order.py's training-order fingerprints).
        old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
        MANIFEST.write_text(json.dumps({**old, **got}, indent=1) + "\n")
        print(f"wrote {MANIFEST}")
        return
    want = json.loads(MANIFEST.read_text())
    ok = True
    for name in got:
        match = got[name] == want.get(name)
        ok &= match
        print(f"{name:20s} {'OK' if match else 'MISMATCH'}  {got[name]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
