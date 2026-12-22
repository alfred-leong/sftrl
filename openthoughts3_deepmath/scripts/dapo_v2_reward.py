"""
GRPO v2 reward (scripts/grpo_dapo17k_v2.sh): scripts/deepmath_reward.py without the overlong penalty, with a
0 / +1 correctness scale and a small format penalty.
    reward = +1    the response closed its thinking and the last \\boxed{} after </think> equals the reference
             0     a \\boxed{} answer after </think>, but wrong
             -0.1  no answer: no </think>, no \\boxed{} after it, or an unparseable one (truncated responses land here)

Why (v1 analysis, Nov 2026): v1 gave a wrong answer -1 and a truncated response -1 plus DAPO's soft overlong
penalty (down to -1 more over the last 4096 tokens), so truncation scored -2 vs -1 for a wrong guess and a correct
answer near the cap was cut to ~+0.2. GRPO learnt to stop early and guess on hard problems. v2 drops the overlong
penalty: a truncated response costs only the -0.1 format penalty, just below a wrong answer, and a correct answer
scores +1 at any length.

Logged reward_extra_info: acc (DAPO group filtering metric), format, truncated, score.

    reward.reward_manager.source=importlib
    reward.reward_manager.name=DapoV2RewardManager
    reward.reward_manager.module.path=scripts/dapo_v2_reward.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cookbook_math_grading import extract_boxed  # noqa: E402
from cookbook_math_reward import safe_grade  # noqa: E402
from deepmath_reward import DeepMathRewardManager  # noqa: E402

CORRECT, WRONG, NO_FORMAT = 1.0, 0.0, -0.1


def compute_score(solution_str, ground_truth, length, budget) -> dict:
    answer = None
    if "</think>" in solution_str:
        try:
            answer = extract_boxed(solution_str.rsplit("</think>", 1)[1])
        except ValueError:
            pass
    correct = answer is not None and safe_grade(answer, ground_truth)
    score = CORRECT if correct else WRONG if answer is not None else NO_FORMAT
    return {
        "score": score,
        "acc": float(correct),
        "format": float(answer is not None),
        "truncated": float(length >= budget),
    }


class DapoV2RewardManager(DeepMathRewardManager):
    """DeepMathRewardManager's length/budget bookkeeping, scored with this module's compute_score."""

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
