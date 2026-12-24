"""Unit test for Phase 7: Tier B visual-embedding referential training and embedding TopSim."""

from __future__ import annotations

import numpy as np

from lexicon.algos import ReferentialTrainConfig, train_referential_pair
from lexicon.data import TierBSplits
from lexicon.envs import TierBReferentialEnv


def test_tier_b_gumbel_learns_unseen_classes_and_computes_both_topsims() -> None:
    rng = np.random.default_rng(707)
    # Construct 30 synthetic visual classes grounded in 3 latent orthogonal prototypes per factor
    num_cls = 30
    factors = rng.integers(0, 3, size=(num_cls, 3), dtype=np.int64)
    basis = rng.normal(size=(3, 3, 48)).astype(np.float32)

    imgs_list = []
    cls_idx_list = []
    for c in range(num_cls):
        proto = basis[0, factors[c, 0]] + basis[1, factors[c, 1]] + basis[2, factors[c, 2]]
        for _ in range(6):
            vec = proto + rng.normal(scale=0.25, size=48).astype(np.float32)
            vec /= max(float(np.linalg.norm(vec)), 1e-8)
            imgs_list.append(vec)
            cls_idx_list.append(c)

    embs = np.stack(imgs_list, axis=0)
    cls_arr = np.array(cls_idx_list, dtype=np.int64)
    splits = TierBSplits(
        embeddings=embs,
        image_ids=np.arange(1, len(embs) + 1, dtype=np.int64),
        image_class_idx=cls_arr,
        class_factors=factors,
        class_names=[f"Species_{c}" for c in range(num_cls)],
        selected_groups=["has_wing_pattern", "has_bill_shape", "has_throat_color"],
        group_value_names=[["v0", "v1", "v2"] for _ in range(3)],
        train_classes=np.arange(0, 18, dtype=np.int64),
        val_classes=np.arange(18, 24, dtype=np.int64),
        test_classes=np.arange(24, 30, dtype=np.int64),
        class_to_images={c: np.nonzero(cls_arr == c)[0] for c in range(num_cls)},
    )
    env = TierBReferentialEnv(splits, num_candidates=4, same_image_target=False)
    cfg = ReferentialTrainConfig(
        method="gumbel",
        vocab_size=10,
        max_len=3,
        num_candidates=4,
        use_eos=False,
        hidden_dim=64,
        embed_dim=32,
        lr=3e-3,
        batch_size=64,
        epochs=25,
        batches_per_epoch=12,
        eval_batches=6,
        eval_every=25,
        seed=19,
    )
    out = train_referential_pair(env, cfg, device="cpu", track_val_structure=False)
    # Zero-shot unseen test species accuracy should beat 0.25 chance significantly
    assert out["summary"]["test_acc"] > 0.55, out["summary"]
    assert out["summary"]["embedding_topsim"] is not None
