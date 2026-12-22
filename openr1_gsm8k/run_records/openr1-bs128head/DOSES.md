# bs128head dose checkpoints (Study E quintiles)

LoRA (r=32, +lm_head) SFT checkpoints of the `bs128head` OpenR1-Math run on
Qwen3-4B-Base (base model: `../Qwen3-4B-Base`). Renamed from their original
step-numbered directories 2026-08-14; mapping per the Phase 3 quintile merge
(`logs/openr1/phase3-bs128head.log` in the repo):

| dose | original checkpoint | step | tokens seen |
|------|--------------------|------|-------------|
| p20  | checkpoint-128     | 128  | 70,561,510  |
| p40  | checkpoint-290     | 290  | 158,444,950 |
| p60  | checkpoint-419     | 419  | 228,049,514 |
| p80  | checkpoint-580     | 580  | 315,369,055 |
| p100 | checkpoint-final   | 710  | 385,463,832 |

`manifest.json` / `trainer_state.json` in this directory still reference the
original step-numbered paths on /external2. p00 = the raw base model (no SFT).
