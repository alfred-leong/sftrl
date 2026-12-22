"""Diversity / collapse signal logged from inside the reward pipeline.

This is a reward-shaped hook that contributes NO reward (returns all None) but, via
trl's injected ``log_metric`` callback, emits a lexical-diversity metric computed
across the G generations of each prompt group:
  - diversity/distinct_2 : mean distinct-2 (unique bigrams / total bigrams) per completion
  - diversity/unique_frac : fraction of unique completions within each prompt group

trl's built-in mean per-token ``entropy`` (and ``eval_entropy``) already captures
distribution sharpening; this adds an output-space view of mode collapse. Works in
both train and eval automatically.
"""

from __future__ import annotations

from .utils import completion_text


def _distinct2(text: str) -> float:
    toks = text.split()
    if len(toks) < 2:
        return 0.0
    bigrams = list(zip(toks, toks[1:]))
    return len(set(bigrams)) / len(bigrams)


def make_diversity_metric(num_generations: int):
    def diversity_metric(*, prompts=None, completions, completion_ids=None,
                         source=None, log_metric=None, **kwargs):
        texts = [completion_text(c) for c in completions]
        if log_metric is not None and texts:
            d2 = [_distinct2(t) for t in texts]
            log_metric("diversity/distinct_2", sum(d2) / len(d2))
            # unique-completion fraction within each contiguous group of G
            uniq = []
            for start in range(0, len(texts), num_generations):
                block = texts[start:start + num_generations]
                if block:
                    uniq.append(len(set(block)) / len(block))
            if uniq:
                log_metric("diversity/unique_frac", sum(uniq) / len(uniq))
        return [None] * len(completions)

    diversity_metric.__name__ = "diversity"
    return diversity_metric
