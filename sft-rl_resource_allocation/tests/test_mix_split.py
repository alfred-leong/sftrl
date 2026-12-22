"""Mixed SFT->GRPO allocation: SFT problems (pool[:n]) and GRPO prompts (pool[n:]) are disjoint,
and neither contains a validation problem."""
import pandas as pd
import pytest

from src.data import ROOT, data_cfg

SPLITS = ROOT / data_cfg()["splits_dir"]


@pytest.mark.skipif(not (SPLITS / "pool.parquet").exists(), reason="data splits not prepared")
@pytest.mark.parametrize("n", [14034, 28093, 42075, 13591, 27246, 40822])  # Qwen3-1.7B and Llama mixes
def test_sft_rl_problems_disjoint(n):
    pool = pd.read_parquet(SPLITS / "pool.parquet", columns=["orig_idx"])
    val = set(pd.read_parquet(SPLITS / "val.parquet", columns=["orig_idx"]).orig_idx)
    sft, rl = set(pool.orig_idx.iloc[:n]), set(pool.orig_idx.iloc[n:])
    assert len(sft) == n and len(rl) == len(pool) - n
    assert not sft & rl and not (sft | rl) & val
