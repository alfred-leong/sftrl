"""
GRPO reward for math: tinker-cookbook's MathEnv reward (recipes/math_rl/math_env.py with
rl/problem_env.py), for verl.

    reward = format_coef * (correct_format - 1) + correct_answer,   format_coef = 0.1

  content         the response text after its thinking: text after the last </think>; empty if
                  the response opens <think> and never closes it (the cookbook's renderers drop
                  thinking before grading)
  correct_format  the response ended on a stop token (not cut off at max_response_length) and
                  content has a \\boxed{}
  correct_answer  the last \\boxed{} in content equals the reference under the cookbook's sympy
                  grader (1 s timeout)

verl's default reward manager decodes without special tokens, so it cannot tell a clean stop
from a cut-off. CookbookMathRewardManager passes that as extra_info["stopped"]. Configure with
    reward.reward_manager.source=importlib
    reward.reward_manager.name=CookbookMathRewardManager
    reward.reward_manager.module.path=scripts/cookbook_math_reward.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cookbook_math_grading import extract_boxed, grade_answer, run_with_timeout_signal  # noqa: E402

from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase  # noqa: E402

FORMAT_COEF = 0.1
GRADE_TIMEOUT_SEC = 1.0


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return ""
    return text


def safe_grade(given_answer: str, ground_truth: str) -> bool:
    # tinker-cookbook math_env.safe_grade with grader="sympy", timeout=1.0
    out = run_with_timeout_signal(
        grade_answer, args=(given_answer, ground_truth), timeout_seconds=int(math.ceil(GRADE_TIMEOUT_SEC))
    )
    return bool(out)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> dict:
    content = strip_thinking(solution_str)
    try:
        answer = extract_boxed(content)
    except ValueError:
        answer = None
    stopped = bool((extra_info or {}).get("stopped", True))
    correct_format = float(stopped and answer is not None)
    correct_answer = float(answer is not None and safe_grade(answer, ground_truth))
    return {
        "score": FORMAT_COEF * (correct_format - 1) + correct_answer,
        "acc": correct_answer,
        "format": correct_format,
        "stopped": float(stopped),
    }


class CookbookMathRewardManager(RewardManagerBase):
    """Scores one rollout with compute_score, passing extra_info["stopped"]: did the response
    end on a stop token rather than at max_response_length?"""

    def __init__(self, config, tokenizer, compute_score=None, **kwargs):
        super().__init__(config, tokenizer, compute_score)
        self.max_response_length = config.actor_rollout_ref.rollout.response_length
        stop_ids = {tokenizer.eos_token_id}
        for token in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"]:
            ids = tokenizer.encode(token, add_special_tokens=False)
            if len(ids) == 1:
                stop_ids.add(ids[0])
        self.stop_ids = stop_ids - {None}

    async def run_single(self, data):
        item = data[-1:][0]
        response_ids = item.batch["responses"]
        n = int(item.batch["attention_mask"][-response_ids.shape[-1] :].sum())
        valid_ids = response_ids[:n]
        stopped = n > 0 and (int(valid_ids[-1]) in self.stop_ids or n < self.max_response_length)
        # Copy: the n rollouts of a prompt share one extra_info object.
        extra_info = {**(item.non_tensor_batch.get("extra_info", None) or {}), "stopped": stopped}
        text = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(valid_ids, skip_special_tokens=True)
        )
        result = await self.loop.run_in_executor(
            None,
            lambda: compute_score(
                data_source=item.non_tensor_batch["data_source"],
                solution_str=text,
                ground_truth=item.non_tensor_batch["reward_model"]["ground_truth"],
                extra_info=extra_info,
            ),
        )
        return {"reward_score": result["score"], "reward_extra_info": result}
