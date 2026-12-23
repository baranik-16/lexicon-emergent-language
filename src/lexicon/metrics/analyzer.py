"""Unified language analyzer, message-meaning matrix builder, and synthetic benchmark languages."""

from __future__ import annotations

from typing import Any

import numpy as np

from lexicon.metrics.disentanglement import compute_bosdis, compute_mi_and_posdis
from lexicon.metrics.information import compute_lexicon_information_metrics
from lexicon.metrics.topsim import compute_topographic_similarity


def build_message_meaning_matrix(
    factors: np.ndarray,
    messages: np.ndarray,
    vocab_size: int,
    factor_cardinalities: list[int] | None = None,
    attribute_names: list[str] | None = None,
    value_names: list[list[str]] | None = None,
    use_eos: bool = False,
    eos_token_id: int = 0,
) -> dict[str, Any]:
    """Build P(symbol = w at pos j | attribute f = value v) heatmap tensor for Language Lab UI & Phase 9.

    Returns:
      - `prob_tensor`: shape `(total_attr_values, max_len, vocab_size)` conditional probabilities.
      - `row_labels`: list of human-readable `"attr=value"` strings of length `total_attr_values`.
      - `dominant_symbol_grid`: shape `(total_attr_values, max_len)` argmax symbol per cell.
      - `dominant_prob_grid`: shape `(total_attr_values, max_len)` peak symbol probability per cell.
    """
    n, num_factors = factors.shape
    max_len = messages.shape[1]
    if factor_cardinalities is None:
        factor_cardinalities = [int(factors[:, f].max()) + 1 for f in range(num_factors)]

    row_labels: list[str] = []
    rows_prob: list[np.ndarray] = []

    for f in range(num_factors):
        a_name = attribute_names[f] if attribute_names and f < len(attribute_names) else f"attr_{f}"
        card = factor_cardinalities[f]
        for v in range(card):
            v_name = (
                value_names[f][v]
                if value_names and f < len(value_names) and v < len(value_names[f])
                else f"v{v}"
            )
            row_labels.append(f"{a_name}={v_name}")
            mask = factors[:, f] == v
            sub_msgs = messages[mask]
            cell_probs = np.zeros((max_len, vocab_size), dtype=np.float32)
            if len(sub_msgs) > 0:
                for pos in range(max_len):
                    if use_eos and pos > 0:
                        # Exclude positions strictly after first EOS
                        prior_eos = np.any(sub_msgs[:, :pos] == eos_token_id, axis=1)
                        active_toks = sub_msgs[~prior_eos, pos]
                    else:
                        active_toks = sub_msgs[:, pos]
                    if len(active_toks) > 0:
                        valid = active_toks[(active_toks >= 0) & (active_toks < vocab_size)]
                        if len(valid) > 0:
                            bc = np.bincount(valid, minlength=vocab_size).astype(np.float32)
                            cell_probs[pos] = bc / float(len(valid))
            rows_prob.append(cell_probs)

    prob_tensor = np.stack(rows_prob, axis=0)  # (R, L, V)
    dom_sym = np.argmax(prob_tensor, axis=-1).astype(np.int32)
    dom_prob = np.max(prob_tensor, axis=-1).astype(np.float32)

    return {
        "row_labels": row_labels,
        "prob_tensor": prob_tensor,
        "dominant_symbol_grid": dom_sym,
        "dominant_prob_grid": dom_prob,
    }


def analyze_language(
    factors: np.ndarray,
    messages: np.ndarray,
    vocab_size: int,
    meaning_ids: np.ndarray | None = None,
    continuous_embeddings: np.ndarray | None = None,
    factor_cardinalities: list[int] | None = None,
    attribute_names: list[str] | None = None,
    value_names: list[list[str]] | None = None,
    use_eos: bool = False,
    eos_token_id: int = 0,
    topsim_max_samples: int | None = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all compositionality, information-theoretic, and message-meaning matrix analyses on a language table."""
    topsim_res = compute_topographic_similarity(
        meanings=factors,
        messages=messages,
        meaning_metric="hamming",
        use_eos=use_eos,
        eos_token_id=eos_token_id,
        max_samples=topsim_max_samples,
        seed=seed,
    )
    emb_topsim = None
    if continuous_embeddings is not None:
        emb_topsim = compute_topographic_similarity(
            meanings=continuous_embeddings,
            messages=messages,
            meaning_metric="cosine",
            use_eos=use_eos,
            eos_token_id=eos_token_id,
            max_samples=topsim_max_samples,
            seed=seed,
        )["topsim"]

    pos_res = compute_mi_and_posdis(
        factors=factors,
        messages=messages,
        use_eos=use_eos,
        eos_token_id=eos_token_id,
    )
    bos_res = compute_bosdis(
        factors=factors,
        messages=messages,
        vocab_size=vocab_size,
        use_eos=use_eos,
        eos_token_id=eos_token_id,
    )
    info_res = compute_lexicon_information_metrics(
        messages=messages,
        vocab_size=vocab_size,
        meaning_ids=meaning_ids,
        use_eos=use_eos,
        eos_token_id=eos_token_id,
    )
    mm_matrix = build_message_meaning_matrix(
        factors=factors,
        messages=messages,
        vocab_size=vocab_size,
        factor_cardinalities=factor_cardinalities,
        attribute_names=attribute_names,
        value_names=value_names,
        use_eos=use_eos,
        eos_token_id=eos_token_id,
    )

    composite_structure = float((topsim_res["topsim"] + pos_res["posdis"] + bos_res["bosdis"]) / 3.0)

    metrics = {
        "topsim": topsim_res["topsim"],
        "topsim_pvalue": topsim_res["topsim_pvalue"],
        "topsim_is_degenerate": topsim_res["is_degenerate"],
        "embedding_topsim": emb_topsim,
        "posdis": pos_res["posdis"],
        "bosdis": bos_res["bosdis"],
        "composite_structure": composite_structure,
        **info_res,
    }
    return {
        "metrics": metrics,
        "mi_matrix": pos_res["mi_matrix"],
        "nmi_matrix": pos_res["nmi_matrix"],
        "symbol_mi_matrix": bos_res["symbol_mi_matrix"],
        "position_entropies": pos_res["position_entropies"],
        "attribute_entropies": pos_res["attribute_entropies"],
        "message_meaning_matrix": mm_matrix,
    }


def generate_synthetic_benchmark_languages(
    factors: np.ndarray,
    num_values: int,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], int]:
    """Construct hand-made benchmark languages over `factors` (N, F) for validation and unit testing.

    Vocabulary size is set to `V_vocab = F * num_values` so distinct-morpheme compositional
    languages have dedicated symbols per `(factor, value)` pair, while `L = F`.

    Languages produced:
      1. `perfectly_compositional`: `m[i, f] = f * num_values + factors[i, f]` (dedicated morphemes + fixed syntax).
      2. `positional_shared_vocab`: `m[i, f] = factors[i, f]` (fixed positional syntax reusing symbols 0..V-1).
      3. `bag_of_symbols_scrambled`: dedicated morphemes per factor, order randomly permuted per object.
      4. `holistic_bijection`: seeded random 1-to-1 hash assigning each distinct object a unique random message.
      5. `uniform_random`: i.i.d. uniform random tokens from `0..V_vocab-1`.
      6. `degenerate_single_message`: constant message `[1, 1, ..., 1]` for all objects.
    """
    rng = np.random.default_rng(seed)
    n, num_factors = factors.shape
    vocab_size = num_factors * num_values

    # 1. Perfectly Compositional (dedicated factor morphemes + canonical word order)
    offsets = (np.arange(num_factors, dtype=np.int64) * num_values)[None, :]
    comp = (factors + offsets).astype(np.int64)

    # 2. Positional Shared Vocabulary (digit-like positional syntax)
    pos_shared = factors.astype(np.int64).copy()

    # 3. Order-Scrambled Bag-of-Symbols (dedicated morphemes, random order per utterance)
    bos_scrambled = comp.copy()
    for i in range(n):
        bos_scrambled[i] = bos_scrambled[i, rng.permutation(num_factors)]

    # 4. Holistic Bijection (unique random code per meaning destroying factor topology)
    # Draw N unique base-`vocab_size` integers without replacement
    total_msg_space = vocab_size**num_factors
    if total_msg_space < n:
        raise ValueError("Message space smaller than meaning count N.")
    chosen_codes = rng.choice(total_msg_space, size=n, replace=False)
    holistic = np.zeros((n, num_factors), dtype=np.int64)
    rem = chosen_codes.copy()
    for pos in range(num_factors - 1, -1, -1):
        holistic[:, pos] = rem % vocab_size
        rem //= vocab_size

    # 5. Uniform Random Noise
    uniform_rand = rng.integers(0, vocab_size, size=(n, num_factors), dtype=np.int64)

    # 6. Degenerate Single-Message Collapse
    degenerate = np.ones((n, num_factors), dtype=np.int64)

    languages = {
        "perfectly_compositional": comp,
        "positional_shared_vocab": pos_shared,
        "bag_of_symbols_scrambled": bos_scrambled,
        "holistic_bijection": holistic,
        "uniform_random": uniform_rand,
        "degenerate_single_message": degenerate,
    }
    return languages, vocab_size
