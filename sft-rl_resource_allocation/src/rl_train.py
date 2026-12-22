"""Pure-RL arm: GRPO from the base model with verl + vLLM, stopped by the CostLedger.

    python -m src.rl_train --out runs/qwen3-1.7b/rl/main [--budget 500] [--gpus 8] [hydra overrides ...]
    mixed SFT->GRPO: ... --model <sft best> --pool-from <n SFT traces> --prior-usd <SFT spend>

Builds data/rl/{train,val}.parquet from the split (prompt + ground_truth only; validation prompts
are never in train), composes verl's ppo_trainer config with the settings in configs/rl.yaml,
and runs verl's PPO driver with a TaskRunner that registers src.rl_budget.PPOTrainerBudget
(trainer.v1.trainer_mode=budget_sync). Re-running the same command resumes from the latest
checkpoint (verl resume_mode=auto) and continues the ledger.
Reward: src/reward.py:compute_score (binary math-verify correctness, no format/length terms).
"""
from __future__ import annotations

import time

T_LAUNCH = time.time()

import argparse
import os
from pathlib import Path

import pandas as pd
import ray

from src.data import ROOT, as_messages, data_cfg, load_split, load_yaml

VERL_CONFIG_DIR = None


def build_rl_data(pool_from: int = 0) -> tuple[Path, Path]:
    """RL prompts: pool[pool_from:] (purchase order) + val. pool_from > 0 = mixed allocation, where
    pool[:pool_from] are the SFT traces' problems; RL never sees them (written to data/rl/from_<n>/)."""
    out = ROOT / "data/rl" / (f"from_{pool_from}" if pool_from else "")
    out.mkdir(parents=True, exist_ok=True)
    paths = out / "train.parquet", out / "val.parquet"
    if all(p.exists() for p in paths):
        return paths
    for split, p in zip(("pool", "val"), paths):
        df = load_split(split)
        if split == "pool" and pool_from:
            sft_ids = set(df.orig_idx.iloc[:pool_from])
            df = df.iloc[pool_from:]
            assert not sft_ids & set(df.orig_idx), "SFT and RL problems overlap"
            assert len(df) > 0, "no RL problems left"
        pd.DataFrame({
            "data_source": "openr1_math_46k",
            "prompt": [as_messages(x) for x in df.prompt],
            "ability": "math",
            "reward_model": [{"style": "rule", "ground_truth": g} for g in df.ground_truth],
            "extra_info": [{"index": int(i), "split": split} for i in df.orig_idx],
        }).to_parquet(p)
    return paths


def overrides(rl: dict, cost: dict, a, train: Path, val: Path, ngpu: int, out: Path, ckpt: Path) -> list[str]:
    model = ROOT / (a.model or data_cfg()["model_path"])   # patched base (or SFT ckpt); stops on <|im_end|> too
    tok_len = rl["max_tokens_per_gpu"]
    return [
        f"data.train_files={train}", f"data.val_files={val}",
        f"data.train_batch_size={rl['train_batch_prompts']}",
        f"data.max_prompt_length={rl['max_prompt_len']}", f"data.max_response_length={rl['max_response_len']}",
        "data.filter_overlong_prompts=True", "data.truncation=error",
        "data.shuffle=True", f"data.seed={rl['seed']}",
        f"actor_rollout_ref.model.path={model}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.model.use_remove_padding=True",
        f"actor_rollout_ref.actor.optim.lr={rl['lr']}",
        "actor_rollout_ref.actor.optim.lr_scheduler_type=constant",
        f"actor_rollout_ref.actor.optim.lr_warmup_steps={rl['lr_warmup_steps']}",
        f"actor_rollout_ref.actor.optim.weight_decay={rl['weight_decay']}",
        f"actor_rollout_ref.actor.optim.clip_grad={rl['clip_grad']}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={rl['ppo_mini_batch_prompts']}",
        f"actor_rollout_ref.actor.ppo_epochs={rl['ppo_epochs']}",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={tok_len}",
        f"actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu={tok_len}",
        f"actor_rollout_ref.actor.clip_ratio_low={rl['clip_ratio_low']}",
        f"actor_rollout_ref.actor.clip_ratio_high={rl['clip_ratio_high']}",
        f"actor_rollout_ref.actor.use_kl_loss={rl['kl_coef'] > 0}",
        f"actor_rollout_ref.actor.kl_loss_coef={rl['kl_coef']}",
        f"actor_rollout_ref.actor.entropy_coeff={rl['entropy_coeff']}",
        "actor_rollout_ref.actor.calculate_entropy=True",
        f"actor_rollout_ref.actor.loss_agg_mode={rl['loss_agg_mode']}",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.n={rl['rollouts_per_prompt']}",
        f"actor_rollout_ref.rollout.temperature={rl['temperature']}",
        f"actor_rollout_ref.rollout.top_p={rl['top_p']}", "actor_rollout_ref.rollout.top_k=-1",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={rl['rollout_gpu_memory_utilization']}",
        f"actor_rollout_ref.rollout.max_model_len={rl['max_prompt_len'] + rl['max_response_len']}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={tok_len}",
        "actor_rollout_ref.rollout.load_format=safetensors",
        "actor_rollout_ref.rollout.layered_summon=True",
        "algorithm.adv_estimator=grpo", "algorithm.norm_adv_by_std_in_grpo=True",
        "algorithm.use_kl_in_reward=False",
        f"reward.custom_reward_function.path={ROOT / 'src/reward.py'}",
        "reward.custom_reward_function.name=compute_score",
        "trainer.v1.trainer_mode=budget_sync",
        "trainer.total_epochs=1000", "trainer.total_training_steps=1000000",   # the ledger stops the run
        "trainer.save_freq=-1", "trainer.test_freq=-1", "trainer.val_before_train=False",
        f"trainer.default_local_dir={ckpt}",
        "trainer.project_name=sft-rl-budget", f"trainer.experiment_name={out.name}",
        "trainer.logger=[console,file]",
        f"trainer.n_gpus_per_node={ngpu}", "trainer.nnodes=1",
        "trainer.resume_mode=auto",
        f"++budget.usd={a.budget if a.budget is not None else cost['budget_usd']}",
        f"++budget.c_gpu_usd_per_gpu_hour={cost['c_gpu_usd_per_gpu_hour']}",
        f"++budget.num_gpus={ngpu}",
        f"++budget.checkpoint_every_usd={a.checkpoint_every if a.checkpoint_every else rl['checkpoint_every_usd']}",
        f"++budget.launch_time={T_LAUNCH}",
        f"++budget.prior_usd={a.prior_usd}",
        f"++budget.out={out}",
        "++ray_kwargs.ray_init.address=local", "++ray_kwargs.ray_init.include_dashboard=False",
    ]


@ray.remote
class BudgetTaskRunner:
    """verl's TaskRunnerV1.run, plus registering the budget trainer inside the actor."""

    def run(self, config):
        from pprint import pprint

        import transfer_queue as tq
        from omegaconf import OmegaConf

        import src.rl_budget  # noqa: F401  registers trainer_mode=budget_sync
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ, get_trainer_cls
        from verl.utils.logging_utils import configure_verl_logging

        configure_verl_logging()
        trainer_cls = get_trainer_cls(config.trainer.v1.trainer_mode)
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        tq.init(config.transfer_queue)
        trainer = None
        ok = False
        try:
            trainer = trainer_cls(config=config)
            trainer.init()
            alm = AgentLoopManagerTQ.create(config=config, llm_client=trainer.get_llm_client(),
                                            teacher_client=trainer.get_teacher_client(),
                                            reward_loop_worker_handles=trainer.get_reward_handles())
            trainer.fit(alm)
            ok = True
        finally:
            try:
                if getattr(trainer, "logger", None) is not None:
                    trainer.logger.finish(exit_code=0 if ok else 1)
            finally:
                tq.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="run dir for cost.jsonl / summary.json (e.g. runs/qwen3-1.7b/rl/main)")
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--checkpoint-every", type=float, default=None, help="$ between checkpoints (default rl.yaml)")
    ap.add_argument("--gpus", type=int, default=None, help="GPUs (default: cost.yaml num_gpus)")
    ap.add_argument("--model", default=None, help="start checkpoint (default: data.yaml model_path = base)")
    ap.add_argument("--pool-from", type=int, default=0, help="RL prompts = pool[N:] (N = SFT traces bought)")
    ap.add_argument("--prior-usd", type=float, default=0.0, help="spend already used by the SFT stage")
    a, extra = ap.parse_known_args()

    import verl
    from hydra import compose, initialize_config_dir

    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device

    rl, cost = load_yaml("rl.yaml"), load_yaml("cost.yaml")["cost"]
    ngpu = a.gpus or cost["num_gpus"]
    out = Path(a.out)
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "checkpoints" / out.relative_to(ROOT / "runs") if out.is_relative_to(ROOT / "runs") else out / "checkpoints"
    train, val = build_rl_data(a.pool_from)
    ov = overrides(rl, cost, a, train, val, ngpu, out, ckpt) + extra
    (out / "overrides.txt").write_text("\n".join(ov) + "\n")
    os.environ.setdefault("VERL_FILE_LOGGER_PATH", str(out / f"verl_metrics_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"))
    os.environ.setdefault("VERL_ZMQ_RUN_TAG", f"pid{os.getpid()}-")

    cfg_dir = str(Path(verl.__file__).parent / "trainer/config")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        config = compose(config_name="ppo_trainer", overrides=ov)
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    assert config.trainer.use_v1, "expected verl's v1 trainer"
    run_ppo(config, task_runner_class=BudgetTaskRunner)


if __name__ == "__main__":
    main()
