"""
GRPO reward for the DeepMath runs: DeepMath-1.5B's reward (zwhe99/DeepMath,
utils/reward_utils/reward_func.py with verl's naive reward manager + overlong buffer), graded
with the cookbook's sympy grader that scripts/cookbook_math_reward.py uses.

    reward = (+1 if correct else -1) + overlong_penalty

  correct           the response closed its thinking and the last \\boxed{} after </think>
                    equals the reference (no </think>, no \\boxed{} or a wrong answer: -1)
  overlong_penalty  DAPO's soft overlong punishment: 0 up to budget - OVERLONG_BUFFER tokens,
                    then falling linearly to -1 at the budget
                        min(0, -(length - (budget - OVERLONG_BUFFER)) / OVERLONG_BUFFER)
                    budget = the tokens this rollout could generate, min(response_length,
                    max_model_len - prompt length), since prompt + response <= 32768

DeepMath-1.5B used a 4096-token buffer below a 24576-token response cap; ours sits below a cap of
about 32768 - prompt length. Configure with
    reward.reward_manager.source=importlib
    reward.reward_manager.name=DeepMathRewardManager
    reward.reward_manager.module.path=scripts/deepmath_reward.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cookbook_math_grading import extract_boxed  # noqa: E402
from cookbook_math_reward import safe_grade  # noqa: E402

from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase  # noqa: E402

OVERLONG_BUFFER = 4096


def compute_score(solution_str, ground_truth, length, budget) -> dict:
    closed = "</think>" in solution_str
    answer = None
    if closed:
        try:
            answer = extract_boxed(solution_str.rsplit("</think>", 1)[1])
        except ValueError:
            pass
    correct = answer is not None and safe_grade(answer, ground_truth)
    overlong = min(0.0, -(length - (budget - OVERLONG_BUFFER)) / OVERLONG_BUFFER)
    return {
        "score": (1.0 if correct else -1.0) + overlong,
        "acc": float(correct),
        "format": float(answer is not None),
        "overlong_penalty": overlong,
        "truncated": float(length >= budget),
    }


class DeepMathRewardManager(RewardManagerBase):
    """Scores one rollout with compute_score, giving it the rollout's length and token budget."""

    def __init__(self, config, tokenizer, compute_score=None, **kwargs):
        super().__init__(config, tokenizer, compute_score)
        self.response_length = config.actor_rollout_ref.rollout.response_length
        self.max_model_len = config.actor_rollout_ref.rollout.max_model_len or (1 << 30)

    async def run_single(self, data):
        item = data[-1:][0]
        response_ids = item.batch["responses"]
        resp_width = response_ids.shape[-1]
        mask = item.batch["attention_mask"]
        n = int(mask[-resp_width:].sum())
        prompt_len = int(mask[:-resp_width].sum())
        budget = min(self.response_length, self.max_model_len - prompt_len)
        valid_ids = response_ids[:n]
        text = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(valid_ids, skip_special_tokens=True)
        )
        result = await self.loop.run_in_executor(
            None,
            lambda: compute_score(
                solution_str=text,
                ground_truth=item.non_tensor_batch["reward_model"]["ground_truth"],
                length=n,
                budget=budget,
            ),
        )
        return {"reward_score": result["score"], "reward_extra_info": result}
