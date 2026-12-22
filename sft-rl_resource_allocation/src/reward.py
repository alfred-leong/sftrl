"""verl reward entry point: reward.custom_reward_function.path=src/reward.py, name=compute_score.

verl imports this file under a generated module name, so the implementation lives in the importable
module src.grader: its functions pickle by reference into the grading subprocess pool.
"""
from src.grader import compute_score, extract_answer, grade, grade_safe  # noqa: F401
