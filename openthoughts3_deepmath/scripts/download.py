"""
Download OpenThoughts3-1.2M, OpenMathInstruct-2 (GRPO answers), DeepMath-103K (DeepMath GRPO),
DAPO-Math-17k (DAPO-17k GRPO)
and the eight models, at the exact Hugging Face revisions this study used.

    python scripts/download.py data      # -> data/OpenThoughts3-1.2M/
    python scripts/download.py omi2      # -> data/OpenMathInstruct-2/ (GRPO math labels)
    python scripts/download.py deepmath  # -> data/DeepMath-103K/ (scripts/build_deepmath_data.py)
    python scripts/download.py dapo17k   # -> data/DAPO-Math-17k/ (scripts/build_dapo17k_data.py)
    python scripts/download.py models    # -> models/base_{pretrained,finetuned}_models/<name>/

The Llama repos are gated: accept the license on huggingface.co and log in (`hf auth login`).
"""

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent

# repo -> revision (commit sha) downloaded on 2026-10-08
DATASET = ("open-thoughts/OpenThoughts3-1.2M", "61bcf9d4eb38b30295efc2021227a63cc5bb34c8")
OMI2 = ("nvidia/OpenMathInstruct-2", "469216e3f46f4dacf476b382e192485ea51a143e")
# downloaded on 2026-10-15
DEEPMATH = ("zwhe99/DeepMath-103K", "5cf055d1fe3d7a2eb19719ac020211469736ae44")
# downloaded on 2026-10-22
DAPO17K = ("open-r1/DAPO-Math-17k-Processed", "31dd309567e3da778038cc87d868b6097a3ccf68")
# repo -> (folder under models/, revision)
MODELS = {
    "Qwen/Qwen3-4B-Base": ("base_pretrained_models", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
    "Qwen/Qwen3-8B-Base": ("base_pretrained_models", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"),
    "Qwen/Qwen2.5-7B": ("base_pretrained_models", "d149729398750b98c0af14eb82c78cfe92750796"),
    "meta-llama/Llama-3.1-8B": ("base_pretrained_models", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
    "Qwen/Qwen3-4B": ("base_finetuned_models", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "Qwen/Qwen3-8B": ("base_finetuned_models", "b968826d9c46dd6066d109eabc6255188de91218"),
    "Qwen/Qwen2.5-7B-Instruct": ("base_finetuned_models", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "meta-llama/Llama-3.1-8B-Instruct": ("base_finetuned_models", "0e9e39f249a16976918f6564b8830bc894c89659"),
}
# Llama repos also ship original/*.pth (a second copy of the weights); skip it.
MODEL_FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "LICENSE*", "README.md"]


def main(what: str):
    if what == "data":
        repo, rev = DATASET
        print(snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=ROOT / "data" / repo.split("/")[1]))
    elif what == "omi2":
        # OpenThoughts3's math questions come from OpenMathInstruct-2; its expected_answer
        # column is the GRPO reference answer. Only the full `train` split is needed.
        repo, rev = OMI2
        print(
            snapshot_download(
                repo,
                repo_type="dataset",
                revision=rev,
                local_dir=ROOT / "data" / "OpenMathInstruct-2",
                allow_patterns=["data/train-*.parquet", "README.md"],
            )
        )
    elif what == "deepmath":
        repo, rev = DEEPMATH
        print(snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=ROOT / "data" / "DeepMath-103K"))
    elif what == "dapo17k":
        repo, rev = DAPO17K
        print(snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=ROOT / "data" / "DAPO-Math-17k"))
    elif what == "models":
        for name, (folder, rev) in MODELS.items():
            path = snapshot_download(
                name,
                revision=rev,
                local_dir=ROOT / "models" / folder / name.split("/")[1],
                allow_patterns=MODEL_FILES,
            )
            print(path, flush=True)
    else:
        sys.exit(f"unknown target {what!r}; use data, omi2, deepmath, dapo17k or models")


if __name__ == "__main__":
    main(sys.argv[1])
