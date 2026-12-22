"""
Export a full fine-tuning SFT checkpoint (verl FSDP shards) as a standalone HF model, for
evalchemy and as the GRPO start.

  1. verl.model_merger gathers the shards into an HF model (bf16 weights).
  2. Tokenizer and generation_config come from --template (the instruct sibling for base
     models), so the model carries the chat template and stop tokens it trained with.

    python scripts/export_sft.py --ckpt <global_step_N> --template <hf dir> --out <dir>

Usually called through scripts/merge.sh sft. Runs on CPU.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from transformers import AutoTokenizer, GenerationConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--template", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    assert not args.out.exists(), f"{args.out} exists"
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Merge into a temporary folder next to the output, then move it into place.
    tmp = Path(tempfile.mkdtemp(dir=args.out.parent, prefix=f".{args.out.name}."))
    subprocess.run(
        [sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
         "--local_dir", str(args.ckpt), "--target_dir", str(tmp)],
        check=True,
    )
    AutoTokenizer.from_pretrained(args.template).save_pretrained(tmp)
    GenerationConfig.from_pretrained(args.template).save_pretrained(tmp)
    (tmp / "export_info.json").write_text(
        json.dumps({"checkpoint": str(args.ckpt), "template": str(args.template)}, indent=1)
    )
    tmp.rename(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
