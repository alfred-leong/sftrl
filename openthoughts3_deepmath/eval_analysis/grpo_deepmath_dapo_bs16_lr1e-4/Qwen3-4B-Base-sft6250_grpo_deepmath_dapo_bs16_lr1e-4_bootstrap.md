# Qwen3-4B-Base: paired bootstrap of eval differences (from SFT step 6250)
Accuracy points, difference [95% interval], 10,000 question resamples (scripts/eval_paired_bootstrap.py). **Bold**: the interval excludes 0. LiveCodeBenchv5 uses its last repeat only.

## grpo_deepmath_dapo_bs16_lr1e-4 step N - SFT step 6250

| | AIME24 | AIME25 | AMC23 | MATH500 | GPQADiamond | LiveCodeBenchv5 | math4 | mean |
|---|---|---|---|---|---|---|---|---|
| step 25 | +3.0 [-2.0, +8.0] | -2.0 [-6.7, +2.3] | -0.0 [-3.0, +2.7] | -0.4 [-2.2, +1.4] | +3.0 [-0.5, +6.7] | -0.5 [-4.6, +3.5] | +0.1 [-1.8, +2.1] | +0.5 [-1.1, +2.1] |
| step 50 | +2.3 [-1.3, +7.0] | -0.3 [-4.7, +3.7] | +0.2 [-1.5, +2.2] | +0.2 [-1.6, +2.0] | -0.3 [-4.0, +3.5] | +2.2 [-2.2, +6.2] | +0.6 [-0.9, +2.3] | +0.7 [-0.7, +2.2] |
| step 75 | +4.7 [+0.0, +9.7] | +1.0 [-3.0, +5.0] | -0.8 [-3.7, +2.0] | -1.0 [-3.0, +1.0] | **-5.4** [-9.1, -1.7] | +2.2 [-1.9, +6.2] | +1.0 [-0.8, +2.8] | +0.1 [-1.4, +1.6] |
| step 100 | +1.7 [-3.3, +6.7] | +1.7 [-4.0, +7.7] | +0.7 [-1.5, +2.7] | +0.0 [-2.0, +2.0] | -1.2 [-4.9, +2.5] | +1.6 [-2.4, +5.7] | +1.0 [-1.1, +3.2] | +0.8 [-0.9, +2.4] |
