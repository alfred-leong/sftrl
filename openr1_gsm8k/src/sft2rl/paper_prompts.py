"""System messages + prompt formats from the "balance-budget" paper.

Single source of truth so SFT data prep (data/paper_datasets.py) and RL data prep
(rl/data.py) render prompts identically. Copied verbatim from the paper repo
(tuning/data/config.py).
"""

from __future__ import annotations

SYSTEM_MESSAGE_INSTRUCTION_FOLLOWING = (
    "You are a helpful assistant who is an expert at responding to prompts by "
    "carefully following the given instructions"
)

SYSTEM_MESSAGE_GSM8K = (
    "You are a helpful assistant who is an expert at solving math problems. Solve "
    "the following math problem and return the solution in the following format:\n\n"
    "Step 1: <step 1>\nStep 2: <step 2>\n.\n.\nStep n: <step n>\n\n"
    "#### <Final numerical answer>"
)

# The GSM8K user turn wraps the raw question. (Paper: GSM8K_STRING.)
GSM8K_USER = "Question: {question}\nAnswer:"

# Appended to every math problem in BOTH the DeepScaleR RL rollout (rl/data.py) and the
# personas-math SFT (data/paper_datasets.py) so the two render identically. The \boxed{}
# format is what the math-verify reward (rewards/math_reward.py) extracts and scores.
MATH_INSTRUCTION = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)

# ---------------------------------------------------------------------------
# Study E (OpenR1-Math long-CoT). Verbatim system turn shipped with every row of
# Elliott/Openr1-Math-46k-8192 (verified constant + 100/100 targets carry both
# <think>...</think> and \boxed{}). Study D's lesson was that SFT, the GRPO rollout
# and the eval prompt must render identically, so this single string is used by all
# three: data/paper_datasets.py (SFT), rl/data.py (DAPO rollout) and run_lm_eval.sh
# (--system_instruction). Do not reword it — the SFT targets were written to it.
# ---------------------------------------------------------------------------
OPENR1_SYSTEM = (
    "Your task is to follow a systematic, thorough reasoning process before providing "
    "the final solution. This involves analyzing, summarizing, exploring, reassessing, "
    "and refining your thought process through multiple iterations. Structure your "
    "response into two sections: Thought and Solution. In the Thought section, present "
    'your reasoning using the format: "<think>\n {thoughts} </think>\n". Each thought '
    "should include detailed analysis, brainstorming, verification, and refinement of "
    'ideas. After "</think>\n," in the Solution section, provide the final, logical, and '
    "accurate answer, clearly derived from the exploration in the Thought section. If "
    "applicable, include the answer in \\boxed{} for closed-form results like multiple "
    "choices or mathematical solutions."
)
