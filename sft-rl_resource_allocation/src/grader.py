"""Binary correctness grading (implementation; src/reward.py is the verl entry point) with math-verify. Used by RL training and by every evaluation.

Answer extraction (identical everywhere):
  1. If the response contains '</think>', only the text after the last '</think>' is graded.
     A response that opens <think> but never closes it (e.g. truncated at the length cap) has no
     final answer and scores 0.
  2. The final answer is the content of the LAST \\boxed{...} in that text. No \\boxed -> 0.
  3. math_verify.verify(parse(gold), parse(answer)) with gold wrapped as $\\boxed{gold}$.
No format reward, no length penalty.

verl entry point: compute_score(data_source, solution_str, ground_truth, extra_info=None).
"""
from __future__ import annotations

import threading

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

# math-verify defaults (LaTeX + plain-expression extraction, boxed answers prioritised).
_LATEX_CFG = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}) with balanced braces."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    # "\boxed 5" form (no braces) is accepted only if no brace follows directly
    head = text[idx:i]
    if head not in ("\\boxed", "\\fbox", "\\boxed ", "\\fbox "):
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None


def final_answer_region(response: str) -> str | None:
    if "</think>" in response:
        return response.rsplit("</think>", 1)[1]
    if "<think>" in response:
        return None          # thinking never closed
    return response


def extract_answer(response: str) -> str | None:
    region = final_answer_region(response)
    return None if region is None else last_boxed(region)


def _timeouts():
    # math-verify's timeouts use signal.alarm, which only works in the main thread.
    return 5 if threading.current_thread() is threading.main_thread() else None


def grade(response: str, ground_truth: str) -> dict:
    ans = extract_answer(response)
    if ans is None:
        return {"correct": False, "extracted": None}
    t = _timeouts()
    try:
        gold = parse(f"$\\boxed{{{ground_truth}}}$", extraction_config=_LATEX_CFG, parsing_timeout=t)
        pred = parse(f"$\\boxed{{{ans}}}$", extraction_config=_LATEX_CFG, parsing_timeout=t)
        ok = bool(gold) and bool(pred) and verify(gold, pred, timeout_seconds=t)
    except Exception:
        ok = False
    return {"correct": bool(ok), "extracted": ans}


# ---------------------------------------------------------------- hard timeout off the main thread
# math-verify's own timeouts use signal.alarm, which only works on the main thread; verl's reward
# loop calls compute_score from worker threads, and sympy can hang on pathological answers.
# Off the main thread, grading is sent to persistent grader subprocesses (`python -m src.grader
# --serve`, JSON lines over stdin/stdout) that grade on their own main thread, with a hard
# wall-clock limit per request: a timed-out answer scores 0 and that server is killed and replaced.
# No multiprocessing/pickling, so it works from modules verl imports under generated names.
import json
import os
import queue
import selectors
import subprocess
import sys
from pathlib import Path

HARD_TIMEOUT_S = 30.0
N_SERVERS = 8
N_TIMEOUTS = 0
_ROOT = Path(__file__).resolve().parents[1]
_SERVERS: "queue.Queue[_Server] | None" = None
_INIT_LOCK = threading.Lock()


class _Server:
    def __init__(self):
        env = dict(os.environ, PYTHONPATH=f"{_ROOT}:{os.environ.get('PYTHONPATH', '')}")
        self.p = subprocess.Popen([sys.executable, "-m", "src.grader", "--serve"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                  cwd=_ROOT, env=env)

    def ask(self, response: str, ground_truth: str, timeout: float):
        self.p.stdin.write(json.dumps({"r": response, "g": ground_truth}) + "\n")
        self.p.stdin.flush()
        sel = selectors.DefaultSelector()
        sel.register(self.p.stdout, selectors.EVENT_READ)
        ready = sel.select(timeout)
        sel.close()
        if not ready:
            raise TimeoutError
        line = self.p.stdout.readline()
        if not line:
            raise BrokenPipeError("grader server exited")
        return json.loads(line)

    def kill(self):
        try:
            self.p.kill()
            self.p.wait(timeout=5)
        except Exception:
            pass


def _servers() -> "queue.Queue[_Server]":
    global _SERVERS
    with _INIT_LOCK:
        if _SERVERS is None:
            q = queue.Queue()
            for _ in range(N_SERVERS):
                q.put(_Server())
            _SERVERS = q
        return _SERVERS


def grade_safe(response: str, ground_truth: str) -> dict:
    global N_TIMEOUTS
    if threading.current_thread() is threading.main_thread():
        return grade(response, ground_truth)
    if extract_answer(response) is None:              # cheap, no sympy
        return {"correct": False, "extracted": None}
    q = _servers()
    srv = q.get()
    try:
        out = srv.ask(response, ground_truth, HARD_TIMEOUT_S)
    except TimeoutError:
        N_TIMEOUTS += 1
        srv.kill()
        srv = _Server()
        out = {"correct": False, "extracted": extract_answer(response), "timeout": True}
    except (BrokenPipeError, OSError, ValueError):
        srv.kill()
        srv = _Server()
        out = {"correct": False, "extracted": extract_answer(response), "error": True}
    finally:
        q.put(srv)
    return out


def compute_score(data_source=None, solution_str: str = "", ground_truth: str = "", extra_info=None, **_) -> float:
    return 1.0 if grade_safe(solution_str, ground_truth)["correct"] else 0.0


def _serve():
    for line in sys.stdin:
        req = json.loads(line)
        sys.stdout.write(json.dumps(grade(req["r"], req["g"])) + "\n")
        sys.stdout.flush()


if __name__ == "__main__" and "--serve" in sys.argv:
    _serve()
