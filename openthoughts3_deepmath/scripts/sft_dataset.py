"""
verl SFT dataset for OpenThoughts3 rows written by scripts/prepare_data.py.

Each row is one user question and one assistant response. The prompt is the tokenizer's chat
template applied to the question with add_generation_prompt=True; the response is the
OpenThoughts3 text verbatim (it starts with "<think>") followed by the template's end-of-turn
token. Loss is on response tokens only (the cookbook's TrainOnWhat.ALL_ASSISTANT_MESSAGES), and
sequences are cut at data.max_length (the cookbook truncates the same way).

Rows are read from the Arrow IPC copy next to the parquet file (sft.arrow for sft.parquet),
memory-mapped so every rank and dataloader worker shares one page-cache copy.

For validation, loss_groups() labels each row with its domain, so the trainer also logs
val/loss_math, val/loss_code and val/loss_science.

Used through verl's data.custom_cls (path=scripts/sft_dataset.py, name=OpenThoughtsSFTDataset).
"""

from pathlib import Path

import pyarrow as pa
import torch
from torch.utils.data import Dataset

RESPONSE_MARKER = "@@RESPONSE@@"


def end_of_turn_token(tokenizer) -> str:
    """The token the chat template puts after an assistant message (<|im_end|>, <|eot_id|>)."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": RESPONSE_MARKER}],
        tokenize=False,
    )
    eot = text.split(RESPONSE_MARKER)[-1].strip()
    ids = tokenizer.encode(eot, add_special_tokens=False)
    assert len(ids) == 1, f"end of turn {eot!r} is not a single token: {ids}"
    return eot


class OpenThoughtsSFTDataset(Dataset):
    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples: int = -1):
        files = [parquet_files] if isinstance(parquet_files, str) else list(parquet_files)
        assert len(files) == 1, f"expected one parquet file, got {files}"
        self.arrow_path = str(Path(files[0]).with_suffix(".arrow"))
        assert Path(self.arrow_path).exists(), f"{self.arrow_path} missing; run scripts/prepare_data.py"
        if isinstance(tokenizer, str):
            from verl.utils import hf_tokenizer

            tokenizer = hf_tokenizer(tokenizer)
        self.tokenizer = tokenizer
        self.max_length = config.get("max_length")
        assert config.get("truncation", "right") == "right", "only right truncation is supported"
        self.eot = end_of_turn_token(tokenizer)
        self._table = None
        self.length = self._rows().num_rows
        if max_samples is not None and max_samples > 0:
            self.length = min(self.length, max_samples)

    def _rows(self) -> pa.Table:
        # Opened lazily so a pickled copy (dataloader workers) re-maps the file instead of
        # carrying the table's bytes.
        if self._table is None:
            self._table = pa.ipc.open_file(pa.memory_map(self.arrow_path)).read_all()
        return self._table

    def __getstate__(self):
        return {**self.__dict__, "_table": None}

    def loss_groups(self) -> list[str]:
        """Domain of each row (math / code / science). verl's SFT trainer (patched) logs
        val/loss_<domain> next to val/loss when the validation dataset has this method."""
        return self._rows().column("domain").slice(0, self.length).to_pylist()

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        user, assistant = self._rows().column("conversations")[i].as_py()
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user["value"]}], add_generation_prompt=True, tokenize=False
        )
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        response_ids = self.tokenizer.encode(assistant["value"] + self.eot, add_special_tokens=False)
        input_ids = (prompt_ids + response_ids)[: self.max_length]
        loss_mask = ([0] * len(prompt_ids) + [1] * len(response_ids))[: self.max_length]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "position_ids": torch.arange(len(input_ids), dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.long),
        }
