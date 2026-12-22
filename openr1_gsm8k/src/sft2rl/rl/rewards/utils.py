"""Shared helpers for reward functions."""

from __future__ import annotations


def completion_text(completion) -> str:
    """Extract assistant text from a trl completion (conversational or string)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):  # [{"role":"assistant","content": ...}, ...]
        parts = []
        for msg in completion:
            if isinstance(msg, dict):
                parts.append(str(msg.get("content", "")))
            else:
                parts.append(str(msg))
        return "\n".join(parts)
    return str(completion)


def group_means_by_source(values, sources, num_generations):
    """Per-(prompt-group) mean reward, keyed by that group's source.

    trl lays out the batch as G consecutive completions per prompt, so groups are
    contiguous blocks of size ``num_generations``. Returns {source: [group_mean, ...]}.
    """
    out: dict[str, list[float]] = {}
    n = len(values)
    for start in range(0, n, num_generations):
        block_v = [v for v in values[start:start + num_generations] if v is not None]
        if not block_v:
            continue
        src = sources[start]
        out.setdefault(src, []).append(sum(block_v) / len(block_v))
    return out
