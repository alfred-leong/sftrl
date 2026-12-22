"""Download the training dataset, benchmarks and models at pinned Hugging Face revisions.

    python -m src.download [data|bench|models|all|<model name>]

Files land under data/raw/<name>/ and models/<name>/ (local_dir, not the HF cache), so every
later stage reads from a fixed path. Revisions are pinned here; change them only on purpose.
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]

DATA = {
    "openr1_46k": ("Elliott/Openr1-Math-46k-8192", "bd025079093aec0409f535a5b2cae1c28019d917"),
}
BENCH = {
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "aime24": ("HuggingFaceH4/aime_2024", "2fe88a2f1091d5048c0f36abc874fb997b3dd99a"),
    "aime25": ("MathArena/aime_2025", "c94da77eb22bbd6439e62a323bec18493a421302"),
    "amc23": ("math-ai/amc23", "80815d37005feb82cd7f8fbc6901d5d3eff43057"),
}
MODELS = {
    "Qwen3-1.7B-Base": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
    "Qwen3-4B-Base": ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),     # added 2026-11-14
    "Llama-3.2-3B": ("meta-llama/Llama-3.2-3B", "13afe5124825b4f3751f836b40dafda64c1ed062"),   # added 2026-11-14 (base)
}


def fetch(table, kind, sub):
    for name, (repo, rev) in table.items():
        out = ROOT / sub / name
        print(f"{repo}@{rev[:8]} -> {out}", flush=True)
        snapshot_download(repo, repo_type=kind, revision=rev, local_dir=out)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("data", "all"):
        fetch(DATA, "dataset", "data/raw")
    if what in ("bench", "all"):
        fetch(BENCH, "dataset", "data/raw")
    if what in ("models", "all"):
        fetch(MODELS, "model", "models")
    if what in MODELS:                       # e.g. `python -m src.download Qwen3-4B-Base`
        fetch({what: MODELS[what]}, "model", "models")


if __name__ == "__main__":
    main()
