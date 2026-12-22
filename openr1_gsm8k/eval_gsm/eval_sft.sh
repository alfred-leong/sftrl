#!/usr/bin/env bash
# Reproducibly evaluate a merged SFT policy on frozen GSM8K/SVAMP/MultiArith sets.
# Usage: bash eval_sft.sh MODEL_OR_HF_REPO [--output-dir DIR] [--batch-size N] [--revision REV]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:?usage: bash eval_sft.sh MODEL_OR_HF_REPO [--output-dir DIR] [--batch-size N] [--revision REV]}"
shift

python - "$SCRIPT_DIR" "$MODEL" "$@" <<'PY'
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path(sys.argv[1])
model_name = sys.argv[2]

parser = argparse.ArgumentParser(description="Evaluate a merged SFT checkpoint on frozen Math-GSM data.")
parser.add_argument("--output-dir", default="eval-results")
parser.add_argument("--batch-size", type=int, default=1,
                    help="number of prompts to generate together; use 1 to minimize VRAM")
parser.add_argument("--revision", default=None, help="Hub revision when MODEL_OR_HF_REPO is a repo id")
parser.add_argument("--max-new-tokens", type=int, default=1024)
args = parser.parse_args(sys.argv[3:])
if args.batch_size < 1:
    parser.error("--batch-size must be positive")

data_dir = root / "data"
fingerprint = json.loads((data_dir / "fingerprint.json").read_text())
sets = (
    ("gsm8k", "gsm8k_test300.jsonl"),
    ("svamp", "svamp300.jsonl"),
    ("multiarith", "multiarith300.jsonl"),
)

for _, filename in sets:
    path = data_dir / filename
    expected = fingerprint["sets"][path.stem]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = sum(1 for _ in path.open())
    if digest != expected["sha256"] or rows != expected["n"]:
        raise SystemExit(
            f"Frozen-data verification failed for {path}: n={rows}/{expected['n']}, "
            f"sha256={digest}/{expected['sha256']}"
        )
print("Verified frozen evaluation data.")

SYSTEM = (
    "You are a helpful assistant who is an expert at solving math problems. Solve "
    "the following math problem and return the solution in the following format:\n\n"
    "Step 1: <step 1>\nStep 2: <step 2>\n.\n.\nStep n: <step n>\n\n"
    "#### <Final numerical answer>"
)
_HASH_RE = re.compile(r"####\s*([^\n]+)")
_NUM_RE = re.compile(r"-?[$£€]?\d[\d,]*(?:\.\d+)?")


def normalize_number(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip().rstrip(".").replace(",", "").replace("%", "").strip()
    for symbol in "$£€":
        value = value.replace(symbol, "")
    try:
        return float(value.strip())
    except ValueError:
        return None


def extract_answer(text: str) -> str | None:
    tagged = _HASH_RE.findall(text)
    if tagged:
        match = _NUM_RE.search(tagged[-1])
        if match:
            return match.group(0)
    numbers = _NUM_RE.findall(text)
    return numbers[-1] if numbers else None


def score(gold: str, completion: str) -> tuple[float, str | None]:
    prediction = extract_answer(completion)
    gold_number, prediction_number = normalize_number(gold), normalize_number(prediction)
    if gold_number is None or prediction_number is None:
        return float(prediction is not None and prediction.strip() == gold.strip()), prediction
    return float(abs(gold_number - prediction_number) < 1e-6), prediction


dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
device_map = "auto" if torch.cuda.is_available() else None
print(f"Loading {model_name} (dtype={dtype}, device={'CUDA' if torch.cuda.is_available() else 'CPU'})")
tokenizer = AutoTokenizer.from_pretrained(model_name, revision=args.revision)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    model_name, revision=args.revision, torch_dtype=dtype, device_map=device_map,
)
model.eval()
input_device = next(model.parameters()).device


def render(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Question: {question}\nAnswer:"},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    except TypeError as exc:
        raise SystemExit(
            "The installed Transformers/tokenizer does not support enable_thinking=False. "
            "Upgrade transformers for Qwen3-compatible chat-template support."
        ) from exc


out_dir = Path(args.output_dir)
out_dir.mkdir(parents=True, exist_ok=True)
all_predictions: list[dict[str, object]] = []
scores: dict[str, float] = {}
with torch.inference_mode():
    for benchmark, filename in sets:
        rows = [json.loads(line) for line in (data_dir / filename).open()]
        correct = 0.0
        for begin in range(0, len(rows), args.batch_size):
            batch = rows[begin : begin + args.batch_size]
            encoded = tokenizer([render(row["question"]) for row in batch], return_tensors="pt", padding=True)
            encoded = {name: value.to(input_device) for name, value in encoded.items()}
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            prompt_tokens = encoded["input_ids"].shape[1]
            completions = tokenizer.batch_decode(generated[:, prompt_tokens:], skip_special_tokens=False)
            for row, completion in zip(batch, completions):
                value, prediction = score(row["answer"], completion)
                correct += value
                all_predictions.append({
                    "benchmark": benchmark, "id": row["id"], "gold": row["answer"],
                    "prediction": prediction, "correct": value, "completion": completion,
                })
        scores[benchmark] = correct / len(rows)
        print(f"{benchmark:11s} {correct:.0f}/{len(rows)} = {scores[benchmark]:.6f}")

summary = {
    "model": model_name,
    "revision": args.revision,
    "protocol": {
        "generation": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
        "prompt": "Qwen chat template; GSM8K system prompt; enable_thinking=False",
        "metric": "exact numerical match after final ####, else final numeric token",
    },
    "scores": scores,
    "unweighted_average": sum(scores.values()) / len(scores),
}
(out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
with (out_dir / "predictions.jsonl").open("w") as handle:
    for prediction in all_predictions:
        handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
print(f"mean        {summary['unweighted_average']:.6f}")
print(f"Wrote {out_dir / 'results.json'} and {out_dir / 'predictions.jsonl'}")
PY
