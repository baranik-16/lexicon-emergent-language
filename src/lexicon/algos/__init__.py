"""From-scratch RL and differentiable communication algorithms (M1-M4 + baselines)."""

from lexicon.algos.baselines import evaluate_gridworld_baselines, evaluate_referential_baselines
from lexicon.algos.ppo_marl import (
    Game2TrainConfig,
    analyze_guide_protocol,
    compute_episodic_gae,
    evaluate_game2_channel_modes,
    export_game2_replays,
    train_game2_marl,
)
from lexicon.algos.referential_trainers import (
    ReferentialTrainConfig,
    evaluate_referential_pair,
    extract_language_table,
    train_referential_pair,
)

__all__ = [
    "Game2TrainConfig",
    "ReferentialTrainConfig",
    "analyze_guide_protocol",
    "compute_episodic_gae",
    "evaluate_game2_channel_modes",
    "evaluate_gridworld_baselines",
    "evaluate_referential_baselines",
    "evaluate_referential_pair",
    "export_game2_replays",
    "extract_language_table",
    "train_game2_marl",
    "train_referential_pair",
]
