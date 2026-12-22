"""Problem-text normalization shared by the contamination checker and the RL loader.

Both must agree byte-for-byte: scripts/check_contamination.py writes a blocklist of
normalized DAPO problems, and rl/data.py::load_dapo_processed drops rows whose
normalized problem is in it. If the two normalizers ever drift, decontamination
silently stops working -- so there is exactly one implementation, here.
"""

from __future__ import annotations

import re

_WS = re.compile(r"\s+")
_TEX = re.compile(r"\\(?:left|right|!|,|;|:|quad|qquad|displaystyle|textstyle|mathrm|text)\b")
_PUNCT = re.compile(r"[^\w\\{}^_+\-*/=<>().,]")


def norm_problem(s: str) -> str:
    """Collapse whitespace, cosmetic LaTeX and punctuation so that the same problem
    written by two different scrapers compares equal."""
    s = (s or "").lower()
    s = _TEX.sub(" ", s)
    s = s.replace("$", " ").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = _PUNCT.sub(" ", s)
    return _WS.sub(" ", s).strip()


def problem_tokens(s: str) -> set[str]:
    return set(norm_problem(s).split())


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
