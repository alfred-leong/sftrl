"""Short, stable display labels for the 15 training data sources.

trackio renders metric curves with Vega-Lite, whose chart machinery silently
fails to render fields whose names are very long (empirically a ~70-char metric
key like ``val_tulu_v3_9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k_loss``
produces an empty plot, while a short alias plots fine). So per-source val metrics
are logged under these short labels (key = ``val_<label>_loss``, all < 30 chars).

The FULL source name is always kept in ``val_metrics.jsonl`` (per_source_loss
keys) for traceability — only the trackio metric key is shortened.
"""

from __future__ import annotations

import re

# Keyed by the source name as it appears in the data (basename after any "/").
SHORT_LABELS: dict[str, str] = {
    "coconot_converted": "coconot",
    "evol_codealpaca_heval_decontaminated": "evol_codealpaca",
    "flan_v2_converted": "flan_v2",
    "no_robots_converted": "no_robots",
    "numinamath_tir_math_decontaminated": "numinamath",
    "personahub_code_v2_34999": "ph_code",
    "personahub_ifdata_manual_seed_v3_29980": "ph_ifdata",
    "personahub_math_v5_regen_149960": "ph_math",
    "tulu-3-sft-personas-math-grade": "personas_math_grade",
    "tulu_v3.9_open_math_2_gsm8k_50k": "open_math_gsm8k",
    "tulu_v3.9_personahub_math_interm_algebra_20k": "ph_math_algebra",
    "tulu_v3.9_sciriff_10k": "sciriff",
    "tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k": "wildguard",
    "tulu_v3.9_wildchat_100k": "wildchat",
    "tulu_v3.9_wildjailbreak_decontaminated_50k": "wildjailbreak",
}


def short_label(source: str) -> str:
    """Short, vega-safe label for a source (basename). Falls back to a sanitized,
    truncated form for any source not in the table above."""
    base = source.split("/")[-1]
    if base in SHORT_LABELS:
        return SHORT_LABELS[base]
    safe = re.sub(r"[^0-9a-zA-Z]+", "_", base).strip("_")
    return safe[:40]
