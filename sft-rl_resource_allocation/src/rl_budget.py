"""verl trainer with CostLedger hooks, registered as trainer.v1.trainer_mode=budget_sync.

Subclass of verl's synchronous colocated trainer (PPOTrainerSync). Imported inside the Ray
TaskRunner actor by src.rl_train before the trainer class is looked up.

  * charged: everything from driver launch (Ray start, model + vLLM init) through every step
    (rollout generation, reward, old-log-prob pass, actor updates, weight sync);
  * paused (not charged): checkpoint saving ("checkpoint") and verl validation ("eval");
  * budget.prior_usd (mixed SFT->GRPO allocation): spend of the SFT stage, carried into the ledger
    so the stop rule and the $-checkpoint grid are in total (SFT + GRPO) dollars;
  * after each step: write a ledger row with reward / response length / entropy; save a checkpoint
    each time spend crosses a multiple of checkpoint_every_usd; stop cleanly if the next step
    (max of the last 5 step costs) would exceed the budget, saving a final checkpoint.
The ledger state (and the checkpoint->$ map) is stored next to every checkpoint (ledger_state.json)
so a resumed run continues it. A resumed run is charged from its own launch (restart overhead),
but GPU time between the last checkpoint and a crash is not recoverable and is not in the ledger.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

from src.cost_ledger import CostLedger

LOG_KEYS = {
    "critic/score/mean": "reward_mean",
    "critic/rewards/mean": "reward_mean_post",
    "response_length/mean": "response_length_mean",
    "response_length/clip_ratio": "response_clip_ratio",
    "actor/entropy": "entropy",
    "actor/pg_clipfrac": "pg_clipfrac",
    "actor/grad_norm": "grad_norm",
    "actor/lr": "lr",
    "timing_s/step": "step_s",
    "timing_s/gen": "gen_s",
    "timing_s/save_checkpoint": "save_s",
}


@register_trainer("budget_sync")
class PPOTrainerBudget(PPOTrainerSync):

    def on_init_end(self):
        b = self.config.budget
        self.out = Path(b.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ledger = CostLedger(b.usd, b.c_gpu_usd_per_gpu_hour, b.num_gpus, log_path=self.out / "cost.jsonl",
                                 clock=time.time, meta={"arm": "rl"})
        state = self._ledger_state_path(self.global_steps)
        self.saved_steps: dict[int, float] = {}
        if self.global_steps > 0 and state.exists():
            st = json.loads(state.read_text())
            self.ledger.load_state_dict(st["ledger"] if "ledger" in st else st)
            self.saved_steps = {int(k): v for k, v in st.get("saved_steps", {}).items()}
            self.ledger.log(self.global_steps, event="resume")
        elif float(b.get("prior_usd", 0.0)) > 0:
            # mixed allocation: the SFT stage's spend counts toward this budget (and the $ checkpoint grid)
            self.ledger.set_prior(float(b.prior_usd))
        # charge from process launch, including on resume (restart overhead is real GPU spend)
        self.ledger.start(at=float(b.launch_time))
        every = float(b.checkpoint_every_usd)
        self.milestones = [every * k for k in range(1, int(b.usd // every) + 1)]
        self.done_ms = {m for m in self.milestones if self.ledger.cum_total_usd >= m}
        self.stop_reason = None
        self.ledger.log(self.global_steps, event="init_done")
        super().on_init_end()
        self.ledger.begin_unit()

    def on_train_begin(self):
        super().on_train_begin()
        # resumed runs restore recent step costs; refuse to start a step that cannot fit
        if not self.ledger.can_afford(self.ledger.next_unit_estimate()):
            self.stop_reason = "budget"
            self.total_training_steps = self.global_steps - 1     # fit() loop body never runs

    # ---------------------------------------------------------------- pauses
    def _ledger_state_path(self, step: int) -> Path:
        return Path(self.config.trainer.default_local_dir) / f"global_step_{step}" / "ledger_state.json"

    def _save_checkpoint(self):
        self.saved_steps[self.global_steps] = self.ledger.cum_total_usd     # spend at which this model exists
        with self.ledger.paused("checkpoint"):
            super()._save_checkpoint()
            p = self._ledger_state_path(self.global_steps)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"ledger": self.ledger.state_dict(),
                                     "saved_steps": {str(k): v for k, v in self.saved_steps.items()}}))
        self.ledger.log(self.global_steps, event="checkpoint", path=str(p.parent))

    def on_validate_begin(self):
        self._val_cm = self.ledger.paused("eval")
        self._val_cm.__enter__()

    def on_validate_end(self):
        self._val_cm.__exit__(None, None, None)

    # ---------------------------------------------------------------- per step
    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        out = super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        if self.ledger.crossed(self.milestones, self.done_ms) and global_steps not in self.saved_steps:
            self._save_checkpoint()
        extra = {v: float(metrics[k]) for k, v in LOG_KEYS.items() if k in metrics}
        row = self.ledger.end_unit(global_steps, **extra)
        for k in ("cum_trace_usd", "cum_gpu_usd", "cum_total_usd", "gpu_hours", "remaining_usd", "unit_usd"):
            metrics[f"cost/{k}"] = row[k]
        print(f"[budget] step {global_steps} reward {extra.get('reward_mean', float('nan')):.3f} "
              f"len {extra.get('response_length_mean', float('nan')):.0f} ent {extra.get('entropy', float('nan')):.3f} "
              f"step ${row['unit_usd']:.2f} total ${row['cum_total_usd']:.2f} / ${self.ledger.budget:.2f}", flush=True)
        if not self.ledger.can_afford(self.ledger.next_unit_estimate()):
            self.stop_reason = "budget"
            self.total_training_steps = global_steps      # fit() loop exits after this step
        return out

    def on_train_end(self):
        last = self.global_steps - 1                     # fit() already incremented
        if last > 0 and last not in self.saved_steps and not self._ledger_state_path(last).exists():
            self.global_steps = last
            self._save_checkpoint()
            self.global_steps = last + 1
        self.ledger.stop()
        s = self.ledger.summary()
        s.update({"stop_reason": self.stop_reason or "data_exhausted", "steps": last,
                  "checkpoints": {str(k): v for k, v in sorted(self.saved_steps.items())},
                  "checkpoint_dir": str(self.config.trainer.default_local_dir)})
        (self.out / "summary.json").write_text(json.dumps(s, indent=1))
        self.ledger.log(last, event="final", stop_reason=s["stop_reason"])
        super().on_train_end()
