"""Prepare a Llama 3.x BASE checkpoint for this study (weights unchanged).

    EXP=llama-3.2-3b python -m src.prepare_llama     # models/Llama-3.2-3B -> models/Llama-3.2-3B-plain

The base checkpoint ships without a chat template, and (like Qwen3-Base) its chat special tokens
were never trained: <|start_header_id|>, <|end_header_id|>, <|eot_id|> and every other special
token except <|begin_of_text|>/<|end_of_text|> share one placeholder embedding row (tied embeddings).
What this script does:
  * weights: copied unchanged (<think>/</think> are plain text in Llama; nothing to re-initialise).
  * chat template: PLAIN TEXT role markers, no Llama 3 chat special tokens:
        <|begin_of_text|>System: {system}\n\nUser: {problem}\n\nAssistant:\n
    The first version (2026-11-14) used the Llama 3 header template; the base model produced
    gibberish with it (the header/eot tokens share one untrained placeholder embedding), so pure RL
    got reward 0. SFT responses end with the trained <|end_of_text|> (data.yaml: response_end).
  * stop tokens (generation_config eos_token_id; used by vLLM in eval and RL rollouts):
    <|end_of_text|>, <|eot_id|>, and every special token sharing the untrained placeholder row.
Writes reports/<EXP>/prepare_llama.json.
"""
from __future__ import annotations

import json
import shutil

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from src.data import ROOT, data_cfg, xdir

# Plain-text template (2026-11-15). The Llama 3 header/eot tokens are untrained in the base model and
# made it emit gibberish (0/800 correct, see reports/llama-3.2-3b/template_diagnostic.md), so role
# markers are ordinary text; only the trained <|begin_of_text|>/<|end_of_text|> specials are used.
CHAT_TEMPLATE = (
    "{{- bos_token }}"
    "{%- for message in messages %}"
    "{{- message['role'] | capitalize + ': ' + message['content'] | trim + '\\n\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- 'Assistant:\\n' }}{%- endif %}"
)
KEY = "model.embed_tokens.weight"


def main():
    cfg = data_cfg()
    src, dst = ROOT / cfg["hf_download_path"], ROOT / cfg["model_path"]
    tok = AutoTokenizer.from_pretrained(src)
    conf = json.loads((src / "config.json").read_text())
    assert conf.get("tie_word_embeddings"), "expected tied embeddings"

    index = json.loads((src / "model.safetensors.index.json").read_text())
    with safe_open(str(src / index["weight_map"][KEY]), "pt") as f:
        E = f.get_tensor(KEY).float()
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    eos = tok.convert_tokens_to_ids("<|end_of_text|>")
    ref = E[eot]
    special = sorted(set(tok.all_special_ids) | set(range(128000, E.shape[0])))
    rel = {i: float((E[i] - ref).norm() / ref.norm()) for i in special}
    placeholder = [i for i in special if rel[i] < 1e-3]
    assert eot in placeholder and eos not in placeholder
    norms = E.norm(dim=1)
    stop = [eos, eot] + [i for i in placeholder if i != eot]

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.startswith(".") and f.name not in ("tokenizer_config.json", "generation_config.json"):
            shutil.copy(f, dst / f.name)                          # weights byte-identical; original/ (consolidated .pth) skipped
    tc = json.loads((src / "tokenizer_config.json").read_text())
    tc["chat_template"] = CHAT_TEMPLATE
    (dst / "tokenizer_config.json").write_text(json.dumps(tc, indent=2))
    g = json.loads((src / "generation_config.json").read_text())
    g["eos_token_id"] = stop
    (dst / "generation_config.json").write_text(json.dumps(g, indent=2))

    t2 = AutoTokenizer.from_pretrained(dst)
    demo = t2.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                                  tokenize=False, add_generation_prompt=True)
    ids = t2(demo, add_special_tokens=False)["input_ids"]
    assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id, ids
    report = {
        "source": str(src.relative_to(ROOT)), "output": str(dst.relative_to(ROOT)), "weights_changed": False,
        "mean_regular_row_norm": float(norms[:128000].mean()),
        "placeholder_row_norm": float(ref.norm()),
        "n_special_rows_equal_to_eot_placeholder": len(placeholder),
        "trained_special_tokens": {tok.convert_ids_to_tokens(i): float(norms[i]) for i in special if i not in placeholder},
        "stop_token_ids": stop, "n_stop_tokens": len(stop),
        "chat_template": CHAT_TEMPLATE, "demo_prompt": demo, "demo_prompt_ids": ids,
    }
    xdir("reports").mkdir(parents=True, exist_ok=True)
    (xdir("reports") / "prepare_llama.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("stop_token_ids", "demo_prompt_ids")}, indent=1))


if __name__ == "__main__":
    main()
