"""Pure-SFT arm: full fine-tuning with FSDP2, packed sequences, loss on assistant tokens only.

    torchrun --nproc_per_node=G -m src.sft_train --scenario open_r1_class@1.0 --out runs/qwen3-1.7b/sft/<name>
             [--budget 500] [--n N]            # n defaults to src.sft_plan.plan(...)
    torchrun --nproc_per_node=G -m src.sft_train --calibrate --out runs/qwen3-1.7b/sft_calibration

Cost accounting (rank 0 owns the CostLedger):
  * trace cost for the n bought traces is charged before training;
  * GPU time is charged from process launch (model loading, data loading, every training step)
    and paused during validation-loss evaluation and checkpoint saving (logged separately);
  * before each optimizer step the run stops if the next step (max of recent step costs) would
    exceed the budget.
Selection: validation loss on the held-out targets every 0.5 epoch; the min-val-loss model is saved
to <out>/best and training stops at the first increase. Cost milestones ($100, ...) save
<out>/milestone_<usd>; the model at stop is <out>/final. Checkpoints are HF safetensors (bf16).
Optional save_every_epochs (sft.yaml) also keeps <out>/epoch_<e> checkpoints (summary["epoch_checkpoints"]).
Not resumable: a crashed run is restarted from scratch (its ledger log is kept for the record).
"""
from __future__ import annotations

import time

T_LAUNCH = time.monotonic()           # charge from process launch (before heavy imports)

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint

from src.cost_ledger import CostLedger
from src.data import ROOT, data_cfg, load_split, load_sft_tokens, load_yaml

BASE_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json")


# ----------------------------------------------------------------------------- model

class LossModel(nn.Module):
    """Wraps the HF causal LM so FSDP2's root unshard covers embed/norm/(tied) lm_head."""

    def __init__(self, hf, chunk: int):
        super().__init__()
        self.hf = hf
        self.chunk = chunk

    def _ce(self, h, y):
        return F.cross_entropy(self.hf.lm_head(h).float(), y, reduction="sum")

    def forward(self, input_ids, position_ids, src_idx, tgt):
        h = self.hf.model(input_ids=input_ids, position_ids=position_ids).last_hidden_state[0]
        h = h.index_select(0, src_idx)
        total = h.new_zeros((), dtype=torch.float32)
        for i in range(0, h.shape[0], self.chunk):
            total = total + checkpoint(self._ce, h[i:i + self.chunk], tgt[i:i + self.chunk], use_reentrant=False)
        return total


def build_model(path: str, chunk: int):
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="flash_attention_2")
    hf.config.use_cache = False
    hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = LossModel(hf, chunk)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in hf.model.layers:
        fully_shard(layer, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    return model


# ----------------------------------------------------------------------------- batching

def balance(ids: list[int], lengths, world: int) -> list[list[int]]:
    """Assign sequences to ranks, longest first to the least-loaded rank (deterministic)."""
    loads, out = [0] * world, [[] for _ in range(world)]
    for i in sorted(ids, key=lambda i: -lengths[i]):
        r = int(np.argmin(loads))
        out[r].append(i)
        loads[r] += lengths[i]
    return out


def pack(ids: list[int], lengths, cap: int) -> list[list[int]]:
    """First-fit-decreasing packing into micro-batches of <= cap tokens."""
    bins, room = [], []
    for i in sorted(ids, key=lambda i: -lengths[i]):
        for b in range(len(bins)):
            if room[b] >= lengths[i]:
                bins[b].append(i)
                room[b] -= lengths[i]
                break
        else:
            bins.append([i])
            room.append(cap - lengths[i])
    return bins


def collate(seqs, prompt_lens, idx: list[int], device):
    ids, pos, src, tgt, off = [], [], [], [], 0
    for i in idx:
        s, p = seqs[i], int(prompt_lens[i])
        L = len(s)
        ids.append(s)
        pos.append(np.arange(L))
        src.append(np.arange(off + p - 1, off + L - 1))
        tgt.append(s[p:])
        off += L
    t = lambda xs: torch.from_numpy(np.concatenate(xs)).to(device)
    return t(ids)[None], t(pos)[None], t(src), t(tgt)


DUMMY = (np.array([0, 0], dtype=np.int64), 1)   # 2-token sequence for ranks with fewer micro-batches


# ----------------------------------------------------------------------------- checkpoints

def save_hf(model, out: Path, base: Path, rank: int, meta: dict):
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        from safetensors import safe_open
        from safetensors.torch import save_file
        keys = []                                     # base may be one file or sharded; output is one file
        for sh in sorted(base.glob("model*.safetensors")):
            with safe_open(str(sh), "pt") as f:
                keys += list(f.keys())
        sd = {k[len("hf."):]: v for k, v in sd.items()}
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        save_file({k: sd[k].to(torch.bfloat16).contiguous() for k in keys}, str(tmp / "model.safetensors"),
                  metadata={"format": "pt"})
        for fn in BASE_FILES:
            if (base / fn).exists():
                shutil.copy(base / fn, tmp / fn)
        (tmp / "sft_meta.json").write_text(json.dumps(meta, indent=1))
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)
    dist.barrier()


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default=None, help="e.g. open_r1_class@1.0 (see configs/cost.yaml)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=None, help="override cost.yaml budget (smoke tests)")
    ap.add_argument("--n", type=int, default=None, help="override planned n")
    ap.add_argument("--calibrate", action="store_true", help="throughput calibration run")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--milestones", default=None, help="comma list of $ milestones (default: sft.yaml)")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)

    cost = load_yaml("cost.yaml")["cost"]
    cfg = load_yaml("sft.yaml")
    base = ROOT / data_cfg()["model_path"]
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    budget = cost["budget_usd"] if a.budget is None else a.budget

    # ---- how many traces
    plan = None
    if a.calibrate:
        n = cfg["calibration_steps"] * cfg["global_batch_seqs"]
        budget = float("inf")
    elif a.n is not None:
        n = a.n
    else:
        from src.sft_plan import plan as make_plan
        plan = make_plan(a.scenario, budget, world)
        n = plan["n"]
    if n < 1:
        raise SystemExit("budget buys no traces")

    ledger = None
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        ledger = CostLedger(budget, cost["c_gpu_usd_per_gpu_hour"], world, log_path=out / "cost.jsonl",
                            meta={"arm": "sft", "scenario": a.scenario, "n": n, "calibrate": a.calibrate})
        ledger.start(at=T_LAUNCH)
        (out / "run_config.json").write_text(json.dumps({"args": vars(a), "sft": cfg, "cost": cost, "plan": plan,
                                                         "world_size": world, "n": n}, indent=1))

    seqs, plens, ttoks = load_sft_tokens("pool", n)
    vseqs, vplens, _ = load_sft_tokens("val")
    lengths = [len(s) for s in seqs]
    if rank == 0 and not a.calibrate:
        c_gen, kf = (cost["trace_price_scenarios"][a.scenario.split("@")[0]], float(a.scenario.split("@")[1]))
        ledger.charge_traces(int(ttoks.sum()), c_gen, kf, n_traces=n)

    model = build_model(str(base), cfg["loss_chunk_tokens"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                            weight_decay=cfg["weight_decay"], fused=True)
    B = cfg["global_batch_seqs"]
    steps_per_epoch = math.ceil(n / B)
    total_steps = cfg["calibration_steps"] if a.calibrate else cfg["e_max"] * steps_per_epoch
    if a.max_steps:
        total_steps = min(total_steps, a.max_steps)
    warmup = max(1, math.ceil(cfg["warmup_ratio"] * total_steps))

    def lr_at(step):           # step is 1-based
        if step <= warmup:
            return cfg["lr"] * step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return cfg["lr"] * (cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * prog)))

    half = steps_per_epoch * cfg["eval_every_epochs"]
    eval_steps = sorted({min(total_steps, max(1, round(k * half))) for k in range(1, int(total_steps / half) + 2)})
    eval_steps = [s for s in eval_steps if s <= total_steps]
    # optional intermediate checkpoints every save_every_epochs (not charged, like all checkpoint I/O);
    # saved as <out>/epoch_<e>, recorded in summary["epoch_checkpoints"], not evaluated by eval_runs
    se = cfg.get("save_every_epochs")
    save_steps = {}
    if se and not a.calibrate:
        for k in range(1, int(cfg["e_max"] / se) + 1):
            st = min(total_steps, max(1, round(k * se * steps_per_epoch)))
            save_steps.setdefault(st, round(k * se, 3))
    ep_saved = {}
    cap = cfg["max_tokens_per_micro"]

    def micro_batches(ids):
        mine = balance(ids, lengths, world)[rank]
        bins = pack(mine, lengths, cap)
        k = torch.tensor([len(bins)], device=dev)
        dist.all_reduce(k, op=dist.ReduceOp.MAX)
        return bins + [None] * (int(k) - len(bins))

    @torch.no_grad()
    def val_loss():
        model.eval()
        vlen = [len(s) for s in vseqs]
        mine = balance(list(range(len(vseqs))), vlen, world)[rank]
        bins = pack(mine, vlen, cap)
        k = torch.tensor([len(bins)], device=dev)
        dist.all_reduce(k, op=dist.ReduceOp.MAX)
        bins += [None] * (int(k) - len(bins))
        tot = torch.zeros(2, device=dev, dtype=torch.float64)
        for b in bins:
            if b is None:
                x = collate([DUMMY[0]], [DUMMY[1]], [0], dev)
                model(*x)
                continue
            x = collate(vseqs, vplens, b, dev)
            tot[0] += model(*x).double()
            tot[1] += x[3].numel()
        dist.all_reduce(tot)
        model.train()
        return float(tot[0] / tot[1])

    def broadcast_flag(v: bool) -> bool:
        t = torch.tensor([1 if v else 0], device=dev)
        dist.broadcast(t, 0)
        return bool(t.item())

    ms_cfg = [float(x) for x in a.milestones.split(",")] if a.milestones else cfg["cost_milestones_usd"]
    milestones = [m for m in ms_cfg if m < budget]
    done_ms, ms_saved = set(), {}
    best = (float("inf"), None, None)          # (val_loss, step, epoch)
    history = []
    stop_reason = "completed_e_max"
    tok_count, t_steady, tok_steady = 0, None, 0
    step = 0
    last_eval_step = None
    model.train()

    def meta(**kw):
        return {"arm": "sft", "scenario": a.scenario, "n": n, "step": step, "epoch": step / steps_per_epoch, **kw}

    def checkpoint_to(name, **kw):
        if rank == 0:
            cm = ledger.paused("checkpoint")
            cm.__enter__()
        save_hf(model, out / name, base, rank, meta(**kw, cum_total_usd=ledger.cum_total_usd if rank == 0 else None))
        if rank == 0:
            cm.__exit__(None, None, None)

    # milestones already crossed by the trace purchase: the model at that spend is the base model
    if rank == 0:
        for m in ledger.crossed(milestones, done_ms):
            ms_saved[m] = {"path": str(base), "step": 0, "cum_total_usd": ledger.cum_total_usd, "note": "base model (traces bought, no training yet)"}

    first_step_est = None
    if plan is not None:
        first_step_est = plan["planned_gpu_usd"] / max(1, total_steps) * 2      # conservative before measurement

    startup_s_holder[0] = time.monotonic() - T_LAUNCH
    if rank == 0:
        ledger.begin_unit()          # unit costs exclude the trace purchase and startup
    while step < total_steps:
        # ---- hard stop
        go = True
        if rank == 0:
            go = ledger.can_afford(ledger.next_unit_estimate(default=first_step_est or 0.0))
        if not broadcast_flag(go):
            stop_reason = "budget"
            break

        epoch, pos = divmod(step, steps_per_epoch)
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(n)
        ids = order[pos * B:(pos + 1) * B].tolist()
        n_tgt = torch.tensor([sum(lengths[i] - int(plens[i]) for i in ids)], device=dev, dtype=torch.float64)
        t0 = time.monotonic()
        lr = lr_at(step + 1)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = torch.zeros((), device=dev, dtype=torch.float64)
        for b in micro_batches(ids):
            if b is None:
                x = collate([DUMMY[0]], [DUMMY[1]], [0], dev)
                (model(*x) * 0.0).backward()
                continue
            x = collate(seqs, plens, b, dev)
            l = model(*x)
            (l * world / n_tgt.item()).backward()
            loss_sum += l.detach().double()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        dist.all_reduce(loss_sum)
        torch.cuda.synchronize()
        step += 1
        dt = time.monotonic() - t0
        ntok = sum(lengths[i] for i in ids)
        tok_count += ntok
        if step == 6:
            t_steady, tok_steady = time.monotonic(), 0
        elif t_steady is not None:
            tok_steady += ntok
        train_loss = float(loss_sum / n_tgt)
        gn = float(gn.full_tensor() if hasattr(gn, "full_tensor") else gn)
        if rank == 0:
            row = ledger.end_unit(step, epoch=step / steps_per_epoch, loss=train_loss, lr=lr, grad_norm=gn,
                                  step_s=dt, tokens=ntok, tokens_per_s=ntok / dt)
            if step % 10 == 1 or step == total_steps:
                print(f"step {step}/{total_steps} ep {step/steps_per_epoch:.2f} loss {train_loss:.4f} lr {lr:.2e} "
                      f"gn {gn:.2f} {ntok/dt:,.0f} tok/s ${row['cum_total_usd']:.2f}", flush=True)

        if a.calibrate:
            continue

        # ---- cost milestones
        new_ms = []
        if rank == 0:
            new_ms = ledger.crossed(milestones, done_ms)
        k = torch.tensor([len(new_ms)] + [0] * 8, device=dev, dtype=torch.float64)
        if rank == 0:
            for j, m in enumerate(new_ms[:8]):
                k[j + 1] = m
        dist.broadcast(k, 0)
        for j in range(int(k[0])):
            m = float(k[j + 1])
            m = int(m) if m.is_integer() else m
            checkpoint_to(f"milestone_{m}", milestone_usd=m)
            if rank == 0:
                ms_saved[m] = {"path": str(out / f"milestone_{m}"), "step": step, "cum_total_usd": ledger.cum_total_usd}

        # ---- intermediate epoch checkpoints (before the upturn check, so the stop epoch is kept too)
        if step in save_steps:
            e = save_steps[step]
            checkpoint_to(f"epoch_{e:g}", epoch_mark=e)
            if rank == 0:
                ep_saved[f"{e:g}"] = {"path": str(out / f"epoch_{e:g}"), "step": step, "cum_total_usd": ledger.cum_total_usd}

        # ---- validation loss / upturn stop
        if step in eval_steps:
            last_eval_step = step
            if rank == 0:
                cm = ledger.paused("eval")
                cm.__enter__()
            vl = val_loss()
            if rank == 0:
                cm.__exit__(None, None, None)
                history.append({"step": step, "epoch": step / steps_per_epoch, "val_loss": vl, "cum_total_usd": ledger.cum_total_usd})
                ledger.log(step, event="val", val_loss=vl, epoch=step / steps_per_epoch)
                print(f"  val_loss {vl:.4f} at epoch {step/steps_per_epoch:.2f}", flush=True)
            if vl < best[0]:
                best = (vl, step, step / steps_per_epoch)
                checkpoint_to("best", val_loss=vl)
            elif cfg["stop_on_val_upturn"]:
                stop_reason = "val_upturn"
                break

    if a.calibrate:
        if rank == 0:
            el = time.monotonic() - t_steady
            res = {"num_gpus": world, "tokens_per_s": tok_steady / el, "steps_measured": step - 6,
                   "startup_s": None, "gpu_hours_per_token": world / 3600 / (tok_steady / el),
                   "global_batch_seqs": B, "max_tokens_per_micro": cap, "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "total_wall_s": time.monotonic() - T_LAUNCH, "cost_usd_not_charged_to_arms": ledger.cum_total_usd}
            res["startup_s"] = startup_s_holder[0]
            path = ROOT / cfg["throughput_file"]
            path.write_text(json.dumps(res, indent=1))
            print(json.dumps(res, indent=1))
        dist.destroy_process_group()
        return

    # ---- final val loss if the stop step was not evaluated (budget stop / e_max reached between evals)
    if step > 0 and last_eval_step != step:
        if rank == 0:
            cm = ledger.paused("eval")
            cm.__enter__()
        vl = val_loss()
        if rank == 0:
            cm.__exit__(None, None, None)
            history.append({"step": step, "epoch": step / steps_per_epoch, "val_loss": vl, "cum_total_usd": ledger.cum_total_usd, "at_stop": True})
            ledger.log(step, event="val", val_loss=vl, epoch=step / steps_per_epoch)
        if vl < best[0]:
            best = (vl, step, step / steps_per_epoch)
            checkpoint_to("best", val_loss=vl)

    # ---- final checkpoint + summary
    checkpoint_to("final", stop_reason=stop_reason)
    if rank == 0:
        for m in milestones:
            if m not in ms_saved:
                ms_saved[m] = None             # not reached
        ledger.stop()
        summ = ledger.summary()
        summ.update({"stop_reason": stop_reason, "steps": step, "steps_per_epoch": steps_per_epoch, "total_steps_planned": total_steps,
                     "epochs_trained": step / steps_per_epoch, "best_val_loss": best[0], "best_step": best[1], "best_epoch": best[2],
                     "val_history": history, "milestones": {str(k): v for k, v in ms_saved.items()}, "epoch_checkpoints": ep_saved,
                     "final_path": str(out / "final"), "best_path": str(out / "best") if best[1] else None, "plan": plan})
        (out / "summary.json").write_text(json.dumps(summ, indent=1))
        ledger.log(step, event="final", stop_reason=stop_reason)
        print(json.dumps({k: summ[k] for k in ("stop_reason", "steps", "best_epoch", "best_val_loss", "cum_total_usd", "unspent_usd", "train_gpu_hours")}))
    dist.destroy_process_group()


startup_s_holder = [None]

if __name__ == "__main__":
    main()
