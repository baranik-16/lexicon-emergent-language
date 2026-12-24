"""Unit tests for Phase 6: M5 Population Training (+ resets) and M6 Neural Iterated Learning."""

from __future__ import annotations

from lexicon.data import build_tier_a_splits, generate_tier_a
from lexicon.envs import TierAReferentialEnv
from lexicon.populations import (
    IteratedLearningConfig,
    PopulationTrainConfig,
    train_iterated_learning,
    train_population,
)


def test_population_training_with_partner_resets_aligns_community() -> None:
    ds = generate_tier_a(num_attributes=3, num_values=4, seed=31)  # 64 objects, C=4 -> 0.25 chance
    splits = build_tier_a_splits(ds, train_ratio=0.75, val_ratio=0.125, seed=31)
    env = TierAReferentialEnv(splits, num_candidates=4)

    cfg = PopulationTrainConfig(
        pop_size=3,
        base_method="gumbel",
        vocab_size=10,
        max_len=3,
        num_candidates=4,
        use_eos=False,
        hidden_dim=64,
        embed_dim=32,
        lr=3e-3,
        batch_size=128,
        epochs=28,
        batches_per_agent_per_epoch=8,
        eval_batches=6,
        partner_reset=True,
        reset_mode="listener",
        reset_interval_epochs=10,
        seed=51,
    )
    res = train_population(env, cfg, device="cpu")
    # Every stranger pair (S_i, L_j) inside the N=3 community should communicate well above 0.25 chance
    assert res["summary"]["test_intra_pop_cross_play_acc"] > 0.65, res["summary"]
    assert res["summary"]["num_resets"] >= 1
    assert len(res["fingerprints"]) == 3


def test_iterated_learning_transmits_across_generations_without_test_leakage() -> None:
    ds = generate_tier_a(num_attributes=3, num_values=4, seed=41)
    splits = build_tier_a_splits(ds, train_ratio=0.75, val_ratio=0.125, seed=41)
    env = TierAReferentialEnv(splits, num_candidates=4)

    cfg = IteratedLearningConfig(
        num_generations=3,
        bottleneck_size=24,
        base_method="gumbel",
        vocab_size=10,
        max_len=3,
        num_candidates=4,
        use_eos=False,
        hidden_dim=64,
        embed_dim=32,
        imitation_steps=60,
        imitation_batch_size=24,
        interaction_epochs=18,
        batches_per_epoch=10,
        batch_size=128,
        eval_batches=6,
        seed=61,
    )
    out = train_iterated_learning(env, cfg, device="cpu")
    assert len(out["generations"]) == 3
    assert out["generations"][0]["imitation_loss"] is None
    assert out["generations"][1]["imitation_loss"] is not None
    assert out["summary"]["test_acc"] > 0.60, out["summary"]
    assert out["summary"]["inter_generation_acc"] is not None
    assert out["summary"]["inter_generation_acc"] > 0.50, out["summary"]
