"""Unit tests for Phase 9: symbol legends, homonym locality, compositional template R2, and cross-seed alignment."""

from __future__ import annotations

import numpy as np

from lexicon.analysis import (
    analyze_homonym_locality_and_synonyms,
    build_symbol_legend,
    compare_languages_across_seeds,
    quantify_compositional_template_fit,
)
from lexicon.data import build_tier_a_splits, generate_tier_a
from lexicon.metrics import generate_synthetic_benchmark_languages


def test_symbol_legend_and_compositional_template_separate_compositional_from_holistic() -> None:
    ds = generate_tier_a(num_attributes=3, num_values=5, seed=17)  # 125 objects
    splits = build_tier_a_splits(ds, train_ratio=0.76, val_ratio=0.12, seed=17)
    langs, vocab_size = generate_synthetic_benchmark_languages(ds.factors, ds.num_values, seed=17)

    comp_msgs = langs["perfectly_compositional"]
    hol_msgs = langs["holistic_bijection"]

    legend = build_symbol_legend(
        factors=ds.factors,
        messages=comp_msgs,
        vocab_size=vocab_size,
        attribute_names=ds.attribute_names,
        value_names=ds.value_names,
        use_eos=False,
    )
    assert len(legend) == vocab_size
    # Every dedicated morpheme in perfectly_compositional has 100% precision for its assigned value!
    assert all(abs(item["precision"] - 1.0) < 1e-6 for item in legend)

    comp_fit = quantify_compositional_template_fit(
        factors=ds.factors,
        messages=comp_msgs,
        train_indices=splits.train_idx,
        test_indices=splits.test_idx,
        vocab_size=vocab_size,
        use_eos=False,
    )
    hol_fit = quantify_compositional_template_fit(
        factors=ds.factors,
        messages=hol_msgs,
        train_indices=splits.train_idx,
        test_indices=splits.test_idx,
        vocab_size=vocab_size,
        use_eos=False,
    )
    assert comp_fit["single_factor_slot_token_acc"] > 0.99
    assert comp_fit["additive_template_exact_msg_acc"] > 0.99
    assert comp_fit["additive_entropy_explained_r2"] > 0.85
    assert comp_fit["additive_entropy_explained_r2"] > hol_fit["additive_entropy_explained_r2"] + 0.80
    assert hol_fit["additive_template_token_acc"] < 0.25


def test_homonym_locality_and_hungarian_seed_alignment() -> None:
    ds = generate_tier_a(num_attributes=4, num_values=4, seed=29)
    # Construct a language that drops the last attribute (colliding neighbors differing by Hamming 1!)
    partial_msgs = ds.factors[:, :3].copy()
    hom = analyze_homonym_locality_and_synonyms(
        factors=ds.factors,
        greedy_messages=partial_msgs,
        use_eos=False,
    )
    assert abs(hom["mean_homonym_hamming_distance"] - 1.0) < 1e-6
    assert hom["homonym_locality_ratio"] < 0.40

    # Permute symbol IDs across two "seeds" -> raw match is low, Hungarian + RSA recover 1.0!
    perm = np.array([2, 3, 0, 1], dtype=np.int64)
    permuted_msgs = perm[partial_msgs]
    align = compare_languages_across_seeds([partial_msgs, permuted_msgs], vocab_size=4, use_eos=False)
    assert align["raw_token_agreement"] < 0.10
    assert abs(align["hungarian_aligned_token_agreement"] - 1.0) < 1e-6
    assert abs(align["message_space_rsa_spearman"] - 1.0) < 1e-6
