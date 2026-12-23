"""Unit tests for Phase 2: zero-leakage splits, referential & gridworld envs, rewards, and determinism."""

from __future__ import annotations

import numpy as np
import torch

from lexicon.data import TierBSplits, build_tier_a_splits, generate_tier_a
from lexicon.envs import (
    BatchedGuideNavigateEnv,
    GridworldConfig,
    TierAReferentialEnv,
    TierBReferentialEnv,
    compute_referential_reward_breakdown,
    mask_messages_after_eos,
)


def test_tier_a_compositional_and_hard_pair_splits_zero_leakage() -> None:
    ds = generate_tier_a(num_attributes=4, num_values=6, seed=42)

    for mode in ("compositional", "hard_pairs"):
        splits = build_tier_a_splits(ds, train_ratio=0.80, val_ratio=0.10, seed=2026, mode=mode)
        tr = set(splits.train_idx.tolist())
        va = set(splits.val_idx.tolist())
        te = set(splits.test_idx.tolist())

        # Strict partition: pairwise disjoint and full coverage
        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)
        assert len(tr) + len(va) + len(te) == ds.num_objects

        # Marginal coverage: every attribute value appears in train
        train_factors = ds.factors[splits.train_idx]
        for f in range(ds.num_attributes):
            assert set(np.unique(train_factors[:, f]).tolist()) == set(range(ds.num_values))

        # No test tuple ever occurs in train or val factor matrices
        train_val_tuples = {
            tuple(row.tolist())
            for row in ds.factors[np.concatenate([splits.train_idx, splits.val_idx])]
        }
        test_tuples = {tuple(row.tolist()) for row in ds.factors[splits.test_idx]}
        assert train_val_tuples.isdisjoint(test_tuples)

        if mode == "hard_pairs":
            # In hard_pairs, NO train or val object has factor_0 == factor_1
            assert not np.any(train_factors[:, 0] == train_factors[:, 1])
            val_factors = ds.factors[splits.val_idx]
            assert not np.any(val_factors[:, 0] == val_factors[:, 1])
            test_factors = ds.factors[splits.test_idx]
            assert np.all(test_factors[:, 0] == test_factors[:, 1])


def test_referential_env_batch_isolation_determinism_and_rewards() -> None:
    ds = generate_tier_a(num_attributes=4, num_values=6, seed=11)
    splits = build_tier_a_splits(ds, seed=99, mode="compositional")
    env = TierAReferentialEnv(splits, num_candidates=8)

    b1 = env.sample_batch("train", batch_size=32, rng=np.random.default_rng(777))
    b2 = env.sample_batch("train", batch_size=32, rng=np.random.default_rng(777))

    assert torch.allclose(b1.target_inputs, b2.target_inputs)
    assert torch.allclose(b1.candidates, b2.candidates)
    assert torch.equal(b1.target_pos, b2.target_pos)
    assert b1.candidates.shape == (32, 8, 24)

    # Verify target slot matches target_inputs and zero test objects appear even as distractors
    test_set = set(splits.test_idx.tolist())
    val_set = set(splits.val_idx.tolist())
    sampled_ids = set(b1.candidate_ids.numpy().ravel().tolist())
    assert sampled_ids.isdisjoint(test_set)
    assert sampled_ids.isdisjoint(val_set)

    for i in range(32):
        t_pos = int(b1.target_pos[i].item())
        assert torch.allclose(b1.candidates[i, t_pos], b1.target_inputs[i])

    # Test EOS masking and reward arithmetic
    raw_msgs = torch.tensor(
        [
            [3, 0, 5, 7],  # EOS at idx 1 -> length 2, post-EOS masked to 0
            [0, 4, 2, 1],  # EOS at idx 0 -> length 1
            [2, 4, 1, 5],  # no EOS -> length 4
        ],
        dtype=torch.int64,
    )
    masked, lengths = mask_messages_after_eos(raw_msgs, eos_token_id=0, use_eos=True)
    expected_masked = torch.tensor([[3, 0, 0, 0], [0, 0, 0, 0], [2, 4, 1, 5]], dtype=torch.int64)
    assert torch.equal(masked, expected_masked)
    assert torch.allclose(lengths, torch.tensor([2.0, 1.0, 4.0]))

    rew = compute_referential_reward_breakdown(
        listener_choices=torch.tensor([1, 2, 0]),
        target_pos=torch.tensor([1, 0, 0]),
        effective_lengths=lengths,
        speaker_entropy=torch.tensor(1.5),
        listener_entropy=torch.tensor(0.5),
        length_penalty_coef=0.1,
        speaker_entropy_coef=0.02,
        listener_entropy_coef=0.01,
    )
    assert torch.allclose(rew["task_reward"], torch.tensor([1.0, 0.0, 1.0]))
    assert torch.allclose(rew["length_penalty_term"], torch.tensor([-0.2, -0.1, -0.4]))


def test_tier_b_referential_env_species_isolation() -> None:
    rng = np.random.default_rng(12)
    # 30 mock species x 4 images = 120 images, split 14 / 8 / 8
    embs = rng.normal(size=(120, 64)).astype(np.float32)
    cls_idx = np.repeat(np.arange(30, dtype=np.int64), 4)
    cls_to_imgs = {c: np.nonzero(cls_idx == c)[0] for c in range(30)}
    tb_splits = TierBSplits(
        embeddings=embs,
        image_ids=np.arange(1, 121, dtype=np.int64),
        image_class_idx=cls_idx,
        class_factors=rng.integers(0, 4, size=(30, 5), dtype=np.int64),
        class_names=[f"Bird_{c}" for c in range(30)],
        selected_groups=[f"has_g{g}" for g in range(5)],
        group_value_names=[[f"v{v}" for v in range(4)] for _ in range(5)],
        train_classes=np.arange(0, 14, dtype=np.int64),
        val_classes=np.arange(14, 22, dtype=np.int64),
        test_classes=np.arange(22, 30, dtype=np.int64),
        class_to_images=cls_to_imgs,
    )
    env_b = TierBReferentialEnv(tb_splits, num_candidates=6, same_image_target=False)
    batch_tr = env_b.sample_batch("train", batch_size=16, rng=np.random.default_rng(1))
    batch_te = env_b.sample_batch("test", batch_size=16, rng=np.random.default_rng(2))

    tr_seen = set(batch_tr.candidate_ids.numpy().ravel().tolist())
    te_seen = set(batch_te.candidate_ids.numpy().ravel().tolist())
    assert tr_seen.issubset(set(range(0, 14)))
    assert te_seen.issubset(set(range(22, 30)))
    assert tr_seen.isdisjoint(te_seen)


def test_gridworld_determinism_comm_modes_and_no_goal_leak_in_walker_obs() -> None:
    cfg = GridworldConfig(grid_size=7, num_walkers=2, max_steps=16, comm_mode="initial")
    env1 = BatchedGuideNavigateEnv(cfg, batch_size=8)
    env2 = BatchedGuideNavigateEnv(cfg, batch_size=8)

    obs1 = env1.reset(np.random.default_rng(404))
    obs2 = env2.reset(np.random.default_rng(404))
    np.testing.assert_allclose(obs1["guide_obs"], obs2["guide_obs"])
    np.testing.assert_allclose(obs1["walker_obs"], obs2["walker_obs"])

    # Verify NO goal leak: mutating goal_landmark changes guide_obs & global_state, NEVER walker_obs!
    env1.goal_landmark = (env1.goal_landmark + 1) % 4
    mutated_obs = env1._build_observations()
    np.testing.assert_allclose(
        obs1["walker_obs"],
        mutated_obs["walker_obs"],
        err_msg="Leak detected: walker_obs changed when goal_landmark changed!",
    )
    assert not np.allclose(obs1["guide_obs"], mutated_obs["guide_obs"])

    # Verify 'initial' comm_mode holds step-0 message constant on step 1
    m0 = np.full((8, 2), 5, dtype=np.int64)
    m1 = np.full((8, 2), 9, dtype=np.int64)
    acts = np.ones((8, 2), dtype=np.int64)
    s_after_0, _, _, _ = env2.step(m0, acts)
    np.testing.assert_array_equal(s_after_0["messages"], m0)
    s_after_1, _, _, _ = env2.step(m1, acts)
    np.testing.assert_array_equal(s_after_1["messages"], m0)

    snap = env2.export_episode_snapshot(0)
    assert snap["grid_size"] == 7
    assert len(snap["landmarks"]) == 4
    assert len(snap["walkers"]) == 2
