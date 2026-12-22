"""GPU check: packed (varlen flash-attn via position_ids) loss == per-sequence loss.
    CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 tests/gpu_check_packing.py"""
import torch, torch.distributed as dist
from src.data import ROOT, data_cfg, load_sft_tokens
from src.sft_train import build_model, collate
dist.init_process_group("nccl"); torch.cuda.set_device(0); dev = torch.device("cuda", 0)
seqs, pl, _ = load_sft_tokens("val", 3)
m = build_model(str(ROOT / data_cfg()["model_path"]), 4096); m.eval()
with torch.no_grad():
    packed = m(*collate(seqs, pl, [0, 1, 2], dev)).item()
    sep = sum(m(*collate(seqs, pl, [i], dev)).item() for i in range(3))
ntok = sum(len(s) - p for s, p in zip(seqs, pl))
print(f"packed {packed/ntok:.5f} separate {sep/ntok:.5f} rel diff {abs(packed-sep)/sep:.2e}")
assert abs(packed - sep) / sep < 2e-3
dist.destroy_process_group()
