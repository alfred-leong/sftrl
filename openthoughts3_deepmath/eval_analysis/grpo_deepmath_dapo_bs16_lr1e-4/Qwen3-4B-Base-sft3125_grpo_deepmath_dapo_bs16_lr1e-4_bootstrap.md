# Qwen3-4B-Base: paired bootstrap of eval differences (from SFT step 3125)
Accuracy points, difference [95% interval], 10,000 question resamples (scripts/eval_paired_bootstrap.py). **Bold**: the interval excludes 0. LiveCodeBenchv5 uses its last repeat only.

## grpo_deepmath_dapo_bs16_lr1e-4 step N - SFT step 3125

| | AIME24 | AIME25 | AMC23 | MATH500 | GPQADiamond | LiveCodeBenchv5 | math4 | mean |
|---|---|---|---|---|---|---|---|---|
| step 25 | -0.0 [-5.7, +5.0] | -3.0 [-7.0, +1.0] | +0.2 [-3.0, +3.5] | -0.2 [-2.2, +1.8] | -1.3 [-5.1, +2.4] | -2.7 [-6.8, +1.4] | -0.7 [-2.7, +1.1] | -1.2 [-2.8, +0.4] |
| step 50 | +1.7 [-4.3, +8.0] | -2.0 [-6.3, +2.0] | +0.7 [-2.5, +4.0] | +0.4 [-1.6, +2.4] | -3.4 [-7.4, +0.5] | -0.3 [-3.8, +3.3] | +0.2 [-1.9, +2.3] | -0.5 [-2.1, +1.2] |
| step 75 | +1.3 [-5.3, +8.0] | **-5.7** [-10.7, -1.0] | +0.2 [-2.7, +3.0] | +0.6 [-1.4, +2.6] | +1.2 [-2.9, +5.2] | +0.8 [-3.3, +4.9] | -0.9 [-3.1, +1.3] | -0.2 [-2.0, +1.5] |
| step 100 | -0.0 [-5.0, +4.7] | **-6.7** [-12.3, -1.0] | +0.0 [-2.8, +2.8] | +0.2 [-1.6, +2.2] | -0.7 [-5.1, +3.5] | -0.5 [-4.6, +3.5] | -1.6 [-3.6, +0.4] | -1.3 [-2.9, +0.4] |
