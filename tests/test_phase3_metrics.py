"""Unit tests for Phase 3: TopSim, PosDis, BosDis, MI, Entropy, Ambiguity, and Cross-Play."""

from __future__ import annotations

import numpy as np

from lexicon.data import generate_tier_a
from lexicon.metrics import (
    analyze_language,
    compute_lexicon_information_metrics,
    evaluate_crossplay_pairs,
    generate_synthetic_benchmark_languages,
    summarize_crossplay_matrix,
)


def test_synthetic_languages_ordering_and_exact_bounds() -> None:
    ds = generate_tier_a(num_attributes=4, num_values=5, seed=101)  # 625 objects
    langs, vocab_size = generate_synthetic_benchmark_languages(
        factors=ds.factors,
        num_values=ds.num_values,
        seed=101,
    )

    reports = {
        name: analyze_language(
            factors=ds.factors,
            messages=msgs,
            vocab_size=vocab_size,
            use_eos=False,
            topsim_max_samples=None,
            seed=101,
        )["metrics"]
        for name, msgs in langs.items()
    }

    comp = reports["perfectly_compositional"]
    pos_shared = reports["positional_shared_vocab"]
    bos_scram = reports["bag_of_symbols_scrambled"]
    holistic = reports["holistic_bijection"]
    rand = reports["uniform_random"]
    degen = reports["degenerate_single_message"]

    # 1. Perfectly compositional scores 1.0 on topsim, posdis, bosdis, vocab_usage, and 0 collisions
    assert abs(comp["topsim"] - 1.0) < 1e-6
    assert abs(comp["posdis"] - 1.0) < 1e-6
    assert abs(comp["bosdis"] - 1.0) < 1e-6
    assert abs(comp["vocab_usage"] - 1.0) < 1e-6
    assert comp["distinct_messages"] == ds.num_objects
    assert abs(comp["homonymy_meanings_per_msg"] - 1.0) < 1e-6
    assert comp["composite_structure"] > holistic["composite_structure"] + 0.85
    assert comp["composite_structure"] > rand["composite_structure"] + 0.85

    # 2. Positional shared vocab has high topsim (~0.89 under Levenshtein due to shifted-digit indel shortcuts
    #    like "1234" vs "2341" having edit distance 2 despite Hamming distance 4), posdis=1.0, and bosdis=0.0!
    assert 0.85 < pos_shared["topsim"] < 0.96
    assert abs(pos_shared["posdis"] - 1.0) < 1e-6
    assert pos_shared["bosdis"] < 0.05

    # 3. Bag-of-symbols scrambled has bosdis=1.0, but low posdis due to randomized word order
    assert abs(bos_scram["bosdis"] - 1.0) < 1e-6
    assert bos_scram["posdis"] < 0.10

    # 4. Holistic bijection is 1-to-1 (homonymy=1, entropy=log2(625)), yet unstructured
    assert holistic["distinct_messages"] == ds.num_objects
    assert abs(holistic["homonymy_meanings_per_msg"] - 1.0) < 1e-6
    assert abs(holistic["topsim"]) < 0.08
    assert holistic["posdis"] < 0.10
    assert holistic["bosdis"] < 0.10

    # 5. Uniform random has near-zero structure and collisions > 0
    assert abs(rand["topsim"]) < 0.08
    assert rand["posdis"] < 0.10

    # 6. Degenerate single-message language handles zero-variance cleanly without NaNs
    assert degen["topsim"] == 0.0
    assert degen["topsim_is_degenerate"] is True
    assert degen["posdis"] == 0.0
    assert degen["bosdis"] == 0.0
    assert degen["distinct_messages"] == 1
    assert abs(degen["homonymy_meanings_per_msg"] - float(ds.num_objects)) < 1e-6


def test_eos_variable_length_synonymy_and_message_meaning_matrix() -> None:
    # 3 meanings repeated twice with different synonymous variable-length messages (eos_token_id = 0)
    factors = np.array(
        [
            [0, 0],
            [0, 0],
            [0, 1],
            [0, 1],
            [1, 0],
            [1, 0],
        ],
        dtype=np.int64,
    )
    meaning_ids = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    messages = np.array(
        [
            [1, 2, 0, 5],  # content (1, 2), post-EOS 5 ignored
            [1, 3, 0, 4],  # content (1, 3) -> synonym for meaning 0!
            [1, 4, 4, 0],  # content (1, 4, 4)
            [1, 4, 4, 0],  # identical -> 1 message for meaning 1
            [2, 0, 3, 3],  # content (2,)
            [2, 0, 1, 2],  # identical canonical content (2,) despite different post-EOS noise!
        ],
        dtype=np.int64,
    )
    info = compute_lexicon_information_metrics(
        messages=messages,
        vocab_size=6,
        meaning_ids=meaning_ids,
        use_eos=True,
        eos_token_id=0,
    )
    # Meaning 0 has 2 distinct messages; meanings 1 and 2 have 1 each -> mean synonymy = (2+1+1)/3 = 4/3
    assert abs(info["synonymy_msgs_per_meaning"] - (4.0 / 3.0)) < 1e-6
    assert abs(info["homonymy_meanings_per_msg"] - (3.0 / 4.0) * 0.0 - 1.0) < 1e-6
    assert abs(info["mean_content_length"] - 2.0) < 1e-6

    full = analyze_language(
        factors=factors,
        messages=messages,
        vocab_size=6,
        meaning_ids=meaning_ids,
        factor_cardinalities=[2, 2],
        attribute_names=["color", "shape"],
        value_names=[["red", "blue"], ["dot", "box"]],
        use_eos=True,
        eos_token_id=0,
    )
    mm = full["message_meaning_matrix"]
    assert len(mm["row_labels"]) == 4
    assert mm["prob_tensor"].shape == (4, 4, 6)


def test_crossplay_summary_and_pair_evaluator() -> None:
    mat = np.array(
        [
            [0.95, 0.20, 0.25],
            [0.22, 0.92, 0.18],
            [0.19, 0.24, 0.94],
        ],
        dtype=np.float64,
    )
    summary = summarize_crossplay_matrix(mat)
    assert abs(summary["self_play_mean"] - np.mean([0.95, 0.92, 0.94])) < 1e-8
    assert abs(summary["cross_play_mean"] - np.mean([0.20, 0.25, 0.22, 0.18, 0.19, 0.24])) < 1e-8
    assert 0.0 < summary["interoperability_ratio"] < 0.30

    # Pair evaluator test
    speakers = [10, 20]
    listeners = [10, 20]
    res = evaluate_crossplay_pairs(speakers, listeners, lambda s, l_id: 0.9 if s == l_id else 0.3)
    assert abs(res["self_play_mean"] - 0.9) < 1e-8
    assert abs(res["cross_play_mean"] - 0.3) < 1e-8
