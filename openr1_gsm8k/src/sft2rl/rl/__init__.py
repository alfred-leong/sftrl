"""GRPO (RL) training + evaluation pipeline for the SFT models.

Mirrors the SFT pipeline's conventions (typed YAML config, trackio logging via a
TrainerCallback, /external2 outputs) but drives trl's GRPOTrainer with per-dataset
custom reward functions over a mixed math/code/instruction-following dataset.
"""
