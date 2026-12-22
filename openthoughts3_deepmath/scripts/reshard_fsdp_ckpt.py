"""
Re-shard a verl FSDP2 actor checkpoint saved on N GPUs so it resumes on M GPUs.

    python scripts/reshard_fsdp_ckpt.py <ckpt>/global_step_<S>/actor --to 8

verl saves one model_/optim_/extra_state_world_size_<N>_rank_<r>.pt per rank and loads the files
for its own world size, so a run cannot resume on a different GPU count. FSDP2 shards every
parameter (and its Adam exp_avg / exp_avg_sq) along dim 0, so this script concatenates the N
local shards of each tensor and splits them again into M, writing world_size_<M> files next to
the originals (which are kept). The model and optimizer files hold DTensors over a 1-D 'fsdp'
mesh; the new ones get the same mesh with M ranks. extra_state (lr scheduler, RNG) is copied,
rank r taking rank r % N's RNG state. Only even dim-0 splits are supported (LoRA dims are
multiples of 8). Run it with the GPUs hidden (CUDA_VISIBLE_DEVICES=); it only touches CPU memory.
"""

import argparse
import copy
import re
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec


def find_world_size(d: Path) -> int:
    sizes = {int(m.group(1)) for f in d.glob("model_world_size_*_rank_*.pt") if (m := re.search(r"world_size_(\d+)_rank", f.name))}
    assert len(sizes) == 1, f"expected one source world size in {d}, found {sizes}"
    return sizes.pop()


def mesh_for(src_mesh, world: int, rank: int):
    """The 1-D mesh src_mesh would be on a `world`-rank run, as seen from `rank`."""
    mesh = copy.copy(src_mesh)
    mesh.__dict__ = dict(src_mesh.__dict__)
    layout = src_mesh._layout
    mesh._layout = type(layout)(tuple(type(a)(shape=(world,), stride=(1,)) for a in layout.axes))
    mesh._rank_map = torch.arange(world, dtype=src_mesh._rank_map.dtype)
    mesh._flatten_rank_map = tuple(range(world))
    mesh._rank = rank
    mesh._coordinate_on_dim = (rank,)
    mesh.__dict__.pop("_hash", None)
    mesh._pg_registry = {}
    return mesh


def reshard(shards: list, world: int, meshes: list) -> list:
    """shards: one value per source rank -> one value per target rank."""
    v0 = shards[0]
    if not isinstance(v0, DTensor):
        return [v0] * world  # e.g. Adam's step count, the same on every rank
    assert v0.placements == (Shard(0),), v0.placements
    full = torch.cat([s._local_tensor for s in shards], dim=0)
    assert tuple(full.shape) == tuple(v0.shape), (full.shape, v0.shape)
    assert full.shape[0] % world == 0, f"dim 0 of {tuple(full.shape)} does not split evenly into {world}"
    out = []
    for r, local in enumerate(full.chunk(world, dim=0)):
        # The constructor, not DTensor.from_local, which would move the shard to the mesh's device.
        spec = DTensorSpec(meshes[r], v0._spec.placements, tensor_meta=v0._spec.tensor_meta)
        out.append(DTensor(local.clone(), spec, requires_grad=v0.requires_grad))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("actor_dir", type=Path)
    p.add_argument("--to", type=int, required=True)
    args = p.parse_args()
    d, M = args.actor_dir, args.to
    N = find_world_size(d)
    load = lambda kind, r: torch.load(d / f"{kind}_world_size_{N}_rank_{r}.pt", weights_only=False, map_location="cpu")

    models = [load("model", r) for r in range(N)]
    src_mesh = next(v for v in models[0].values() if isinstance(v, DTensor)).device_mesh
    meshes = [mesh_for(src_mesh, M, r) for r in range(M)]

    new_models = [{} for _ in range(M)]
    for k in models[0]:
        for r, v in enumerate(reshard([m[k] for m in models], M, meshes)):
            new_models[r][k] = v
    for r in range(M):
        torch.save(new_models[r], d / f"model_world_size_{M}_rank_{r}.pt")
    print(f"model: {len(models[0])} tensors, {N} -> {M} shards")
    del models, new_models

    optims = [load("optim", r) for r in range(N)]
    new_optims = [{"state": {}, "param_groups": copy.deepcopy(optims[0]["param_groups"])} for _ in range(M)]
    for idx in optims[0]["state"]:
        per_rank = [{} for _ in range(M)]
        for key in optims[0]["state"][idx]:
            for r, v in enumerate(reshard([o["state"][idx][key] for o in optims], M, meshes)):
                per_rank[r][key] = v
        for r in range(M):
            new_optims[r]["state"][idx] = per_rank[r]
    for r in range(M):
        torch.save(new_optims[r], d / f"optim_world_size_{M}_rank_{r}.pt")
    print(f"optim: {len(optims[0]['state'])} param states, {N} -> {M} shards")
    del optims, new_optims

    extras = [load("extra_state", r) for r in range(N)]
    for r in range(M):
        e = dict(extras[0])
        e["rng"] = extras[r % N]["rng"]
        torch.save(e, d / f"extra_state_world_size_{M}_rank_{r}.pt")
    print(f"extra_state: {M} files (lr scheduler from rank 0, RNG from rank r % {N})")


if __name__ == "__main__":
    main()
