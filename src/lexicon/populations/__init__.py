"""Population training with partner resets (M5) and Iterated Learning (M6)."""

from lexicon.populations.iterated_learning import (
    IteratedLearningConfig,
    train_iterated_learning,
)
from lexicon.populations.population_trainer import (
    PopulationTrainConfig,
    compute_agent_dialect_fingerprints,
    train_population,
)

__all__ = [
    "IteratedLearningConfig",
    "PopulationTrainConfig",
    "compute_agent_dialect_fingerprints",
    "train_iterated_learning",
    "train_population",
]
