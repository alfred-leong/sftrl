"""
Turn a verl LoRA checkpoint into a standalone HF model (for evalchemy, and as the GRPO start).

  1. verl's FSDP merger gathers the (LoRA-only) checkpoint shards into a PEFT adapter.
  2. The adapter is merged into the base weights. If the base ties lm_head to the input
     embeddings (Qwen3-4B) and the adapter trains lm_head, lm_head is untied first so that
     only the output projection changes, as during training.
  3. Tokenizer and generation_config come from --template (the instruct sibling for base
     models), so the merged model carries the chat template and stop tokens it trained with.

    python scripts/merge_lora.py --ckpt <global_step_N[/actor]> --base <hf dir> \
        --template <hf dir> --out <dir>

Usually called through scripts/merge.sh. Runs on CPU.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def extract_adapter(ckpt: Path, workdir: Path) -> Path:
    """Gather the FSDP shards with verl's merger and write only the LoRA adapter (checkpoints
    are LoRA-only, so verl's own `merge` command, which writes a full model, does not apply)."""
    from verl.model_merger.base_model_merger import ModelMergerConfig
    from verl.model_merger.fsdp_model_merger import FSDPModelMerger

    merger = FSDPModelMerger(
        ModelMergerConfig(
            operation="merge", backend="fsdp", local_dir=str(ckpt), target_dir=str(workdir),
            hf_model_config_path=str(ckpt / "huggingface"),
        )
    )
    world_size = merger._get_world_size()
    mesh, mesh_dim_names = merger._extract_device_mesh_info(merger._load_rank_zero_state_dict(world_size), world_size)
    total_shards, mesh_shape = merger._calculate_shard_configuration(mesh, mesh_dim_names)
    state_dict = merger._load_and_merge_state_dicts(world_size, total_shards, mesh_shape, mesh_dim_names)
    adapter = merger.save_lora_adapter(state_dict)
    assert adapter is not None, f"no LoRA weights in {ckpt}"
    return Path(adapter)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--template", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    assert not args.out.exists(), f"{args.out} exists"
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        adapter = extract_adapter(args.ckpt, Path(tmp))
        adapter_config = json.loads((adapter / "adapter_config.json").read_text())
        targets = adapter_config["target_modules"]
        print(f"adapter {adapter}: r={adapter_config['r']} alpha={adapter_config['lora_alpha']} targets={targets}")

        # Merge in fp32, round to bf16 once at the end.
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
        untied = False
        if "lm_head" in targets and model.config.tie_word_embeddings:
            model.lm_head.weight = torch.nn.Parameter(model.get_input_embeddings().weight.detach().clone())
            model.config.tie_word_embeddings = False
            untied = True
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload().to(torch.bfloat16)
        model.save_pretrained(args.out, safe_serialization=True)
        shutil.copytree(adapter, args.out / "lora_adapter")

    AutoTokenizer.from_pretrained(args.template).save_pretrained(args.out)
    GenerationConfig.from_pretrained(args.template).save_pretrained(args.out)
    (args.out / "merge_info.json").write_text(
        json.dumps(
            {"checkpoint": str(args.ckpt), "base": str(args.base), "template": str(args.template),
             "lora_targets": targets, "untied_lm_head": untied},
            indent=1,
        )
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
