"""
Fingerprint the order a GRPO run reads its prompts in, to check that another machine trains on the
same prompts in the same order.

It builds the train dataset and sampler with verl's own code (create_rl_dataset, which drops
prompts over max_prompt_length tokens under the chat template, and create_rl_sampler, a
torch.Generator seeded with data.seed), using the data settings of scripts/grpo_deepmath.sh, and
hashes the first STEPS * batch prompts it yields: sha256 over (index, reference answer) per prompt.
The order depends on the data file, the tokenizer's chat template (which prompts are too long)
and torch's randperm, so run it in the same verl env as training.

    python scripts/grpo_order.py           # compare against data_manifest.json
    python scripts/grpo_order.py --write   # (re)write its entry in data_manifest.json
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data_manifest.json"
VERL_CONFIG = ROOT / "third_party/verl/verl/trainer/config"
# The tokenizer GRPO loads: the start model's (scripts/grpo_deepmath.sh INIT_PATH, the SFT export
# with the training chat template). It decides which prompts exceed 1024 tokens.
TOKENIZER = ROOT / "checkpoints/sft/Qwen3-4B-Base/hf/global_step_6250"
RUNS = {
    # name: (data file, prompts per step, steps); data settings as in scripts/grpo_deepmath.sh
    "grpo_deepmath_20k_order_100steps": ("data/deepmath/grpo_deepmath_20k.parquet", 128, 100),
}
DATA_OVERRIDES = [
    "data.max_prompt_length=1024",
    "data.max_response_length=32768",
    "data.filter_overlong_prompts=True",
    "data.truncation=error",
    "data.shuffle=True",
    "data.seed=0",
]


def order_fingerprint(data_file: str, batch: int, steps: int) -> dict:
    from hydra import compose, initialize_config_dir

    from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
    from verl.utils import hf_tokenizer

    with initialize_config_dir(config_dir=str(VERL_CONFIG), version_base=None):
        cfg = compose("ppo_trainer", overrides=[f"data.train_files={ROOT / data_file}", *DATA_OVERRIDES])
    tokenizer = hf_tokenizer(str(TOKENIZER))
    dataset = create_rl_dataset(cfg.data.train_files, cfg.data, tokenizer, None, is_train=True)
    sampler = iter(create_rl_sampler(cfg.data, dataset))
    n = batch * steps
    assert len(dataset) >= n, f"{len(dataset)} prompts, fewer than {steps} steps x {batch}"
    rows = [dataset.dataframe[next(sampler)] for _ in range(n)]
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r['extra_info']['index']}\t{r['reward_model']['ground_truth']}\n".encode())
    return {
        "prompts_after_filter": len(dataset),
        "prompts_hashed": n,
        "first_indices": [r["extra_info"]["index"] for r in rows[:5]],
        "index_answer_sha256": h.hexdigest(),
    }


def main():
    got = {name: order_fingerprint(*spec) for name, spec in RUNS.items()}
    want = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    if "--write" in sys.argv:
        MANIFEST.write_text(json.dumps({**want, **got}, indent=1) + "\n")
        print(f"wrote {MANIFEST}")
        return
    ok = True
    for name in got:
        match = got[name] == want.get(name)
        ok &= match
        print(f"{name} {'OK' if match else 'MISMATCH'}  {got[name]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
