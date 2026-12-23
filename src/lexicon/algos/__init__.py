"""From-scratch RL and differentiable communication algorithms (M1-M4 + baselines)."""

from lexicon.algos.baselines import evaluate_gridworld_baselines, evaluate_referential_baselines
from lexicon.algos.referential_trainers import (
    ReferentialTrainConfig,
    evaluate_referential_pair,
    extract_language_table,
    train_referential_pair,
)

__all__ = [
    "ReferentialTrainConfig",
    "evaluate_gridworld_baselines",
    "evaluate_referential_baselines",
    "evaluate_referential_pair",
    "extract_language_table",
    "train_referential_pair",
]
