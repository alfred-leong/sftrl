"""
verl V1 sync replay buffer with DAPO group filtering that also logs how many groups it filtered,
for scripts/grpo_deepmath_dapo.sh. verl's built-in ReplayBuffer does the filtering (a group whose
rollouts all have the same reward_extra_info[metric] is dropped and replaced with fresh prompts);
this subclass only turns it on and adds per-step metrics:

  training/filter_groups/drawn_prompts       prompt groups generated this step (kept + filtered
                                             + finished surplus that was discarded)
  training/filter_groups/same_score_share    share of those groups whose rollouts all scored the
                                             same (no gradient under GRPO)
  training/filter_groups/all_correct_share   ... all correct (metric 1)
  training/filter_groups/all_wrong_share     ... all wrong (metric 0)

verl passes a custom sampler only its sampler_kwargs, so the filter settings go there:

    trainer.v1.sampler.custom_sampler.path=scripts/dapo_replay_buffer.py
    trainer.v1.sampler.custom_sampler.name=DapoReplayBuffer
    ++trainer.v1.sampler.sampler_kwargs.filter_groups_metric=acc
    ++trainer.v1.sampler.sampler_kwargs.train_batch_size=128
    algorithm.filter_groups.enable=True    # makes verl's dataloader fetch one prompt at a time

The settings match what verl's trainer passes its built-in ReplayBuffer when
algorithm.filter_groups.enable=True (gen_batch_size 1, max_inflight_gen_batches 1).
"""

from verl.trainer.ppo.v1.replay_buffer import DAPO_FILTERED_REWARD_COUNTS_KEY, ReplayBuffer

PREFIX = "training/filter_groups"


class DapoReplayBuffer(ReplayBuffer):
    def __init__(self, sampler_kwargs, **kwargs):
        super().__init__(
            sampler_kwargs=sampler_kwargs,
            filter_groups_metric=str(sampler_kwargs["filter_groups_metric"]),
            train_batch_size=int(sampler_kwargs["train_batch_size"]),
            gen_batch_size=1,
            max_inflight_gen_batches=int(sampler_kwargs.get("max_inflight_gen_batches", 1)),
            **kwargs,
        )
        assert self.trainer_mode == "sync", "DapoReplayBuffer is the sync replay buffer"

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        if partition_id == "val":
            return batch, metrics
        filtered = metrics.get(f"{PREFIX}/evicted_samples", 0)
        drawn = batch_size + filtered + metrics.get(f"{PREFIX}/discarded_surplus_samples", 0)
        counts = metrics.get(DAPO_FILTERED_REWARD_COUNTS_KEY, {})
        metrics[f"{PREFIX}/drawn_prompts"] = drawn
        metrics[f"{PREFIX}/same_score_share"] = filtered / drawn
        metrics[f"{PREFIX}/all_correct_share"] = counts.get(1.0, 0) / drawn
        metrics[f"{PREFIX}/all_wrong_share"] = counts.get(0.0, 0) / drawn
        return batch, metrics
