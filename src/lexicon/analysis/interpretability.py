"""Deep language interpretability: symbol legends, homonym locality, Zipf checks, compositional template R2, and cross-seed RSA."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from lexicon.data.tier_a import pairwise_hamming_distance
from lexicon.metrics.disentanglement import (
    discrete_entropy_bits,
    discrete_mutual_information_bits,
)
from lexicon.metrics.information import canonicalize_messages
from lexicon.metrics.topsim import (
    extract_effective_message_lengths,
    pairwise_levenshtein_condensed,
)

# 24 distinct high-legibility geometric/symbolic glyphs paired with OKLCH hue angles
SYMBOL_GLYPHS: list[str] = [
    "⊘",  # 0: reserved/default EOS glyph when use_eos=True
    "◆",
    "●",
    "▲",
    "■",
    "★",
    "◈",
    "▼",
    "⬡",
    "✦",
    "◉",
    "⬟",
    "⬢",
    "✧",
    "⊕",
    "⊗",
    "⟐",
    "⏣",
    "◒",
    "◓",
    "⬠",
    "❖",
    "✶",
    "⊞",
]


def symbol_visual_identity(symbol_id: int, vocab_size: int, use_eos: bool = True, eos_token_id: int = 0) -> dict[str, Any]:
    """Assign each discrete symbol a deterministic geometric glyph and perceptual OKLCH colour."""
    glyph = SYMBOL_GLYPHS[symbol_id % len(SYMBOL_GLYPHS)]
    if use_eos and symbol_id == eos_token_id:
        return {
            "symbol_id": int(symbol_id),
            "glyph": "⊘",
            "name": "EOS",
            "is_eos": True,
            "oklch_hue": 250.0,
            "oklch_light": "oklch(0.56 0.03 250)",
            "oklch_dark": "oklch(0.68 0.03 250)",
        }

    # Golden-angle-offset hue wheel across [0, 360) for maximal adjacent contrast
    hue = round((float(symbol_id) * 137.508 + 18.0) % 360.0, 2)
    return {
        "symbol_id": int(symbol_id),
        "glyph": glyph,
        "name": f"sym_{symbol_id}",
        "is_eos": False,
        "oklch_hue": hue,
        "oklch_light": f"oklch(0.54 0.165 {hue})",
        "oklch_dark": f"oklch(0.76 0.155 {hue})",
    }


def build_symbol_legend(
    factors: np.ndarray,
    messages: np.ndarray,
    vocab_size: int,
    attribute_names: list[str],
    value_names: list[list[str]],
    use_eos: bool = True,
    eos_token_id: int = 0,
) -> list[dict[str, Any]]:
    """Infer what each symbol in `0..vocab_size-1` tracks across attributes, values, and positions."""
    n, num_factors = factors.shape
    max_len = messages.shape[1]
    tuples, _ = canonicalize_messages(messages, use_eos=use_eos, eos_token_id=eos_token_id)

    presence = np.zeros((n, vocab_size), dtype=np.int32)
    pos_counts = np.zeros((vocab_size, max_len), dtype=np.int64)
    total_occurrences = np.zeros(vocab_size, dtype=np.int64)

    for i, tup in enumerate(tuples):
        for pos, tok in enumerate(tup):
            if 0 <= tok < vocab_size:
                presence[i, tok] = 1
                pos_counts[tok, pos] += 1
                total_occurrences[tok] += 1

    legend: list[dict[str, Any]] = []
    for sym in range(vocab_size):
        vis = symbol_visual_identity(sym, vocab_size, use_eos=use_eos, eos_token_id=eos_token_id)
        if vis["is_eos"]:
            eos_emitted = int(np.sum(np.any(messages == eos_token_id, axis=1)))
            legend.append(
                {
                    **vis,
                    "utterance_frequency": round(eos_emitted / max(float(n), 1.0), 4),
                    "total_count": eos_emitted,
                    "dominant_position": int(max_len - 1),
                    "top_attribute": "boundary",
                    "top_value": "end_of_message",
                    "mi_bits": 0.0,
                    "precision": 1.0,
                    "lift": 1.0,
                    "summary": "End-of-sequence (<EOS>) boundary marker terminating active symbols.",
                }
            )
            continue

        pres_col = presence[:, sym]
        utt_count = int(pres_col.sum())
        if utt_count == 0:
            legend.append(
                {
                    **vis,
                    "utterance_frequency": 0.0,
                    "total_count": 0,
                    "dominant_position": None,
                    "top_attribute": None,
                    "top_value": None,
                    "mi_bits": 0.0,
                    "precision": 0.0,
                    "lift": 0.0,
                    "summary": "Unused symbol in current lexicon.",
                }
            )
            continue

        mis = [discrete_mutual_information_bits(pres_col, factors[:, f]) for f in range(num_factors)]
        best_f = int(np.argmax(mis))
        best_mi = float(mis[best_f])
        attr_name = attribute_names[best_f] if best_f < len(attribute_names) else f"attr_{best_f}"

        # Find specific attribute value with highest enrichment / precision given symbol presence
        sub_vals = factors[pres_col == 1, best_f]
        card = len(value_names[best_f]) if best_f < len(value_names) else int(factors[:, best_f].max()) + 1
        val_counts = np.bincount(sub_vals, minlength=card)
        best_v = int(np.argmax(val_counts))
        precision = float(val_counts[best_v]) / float(utt_count)
        base_rate = max(float(np.mean(factors[:, best_f] == best_v)), 1e-6)
        lift = precision / base_rate
        val_label = (
            value_names[best_f][best_v]
            if best_f < len(value_names) and best_v < len(value_names[best_f])
            else f"v{best_v}"
        )
        dom_pos = int(np.argmax(pos_counts[sym]))

        summary_text = (
            f"Tracks {attr_name}={val_label} (MI = {best_mi:.3f} bits, "
            f"{precision * 100:.1f}% precision, {lift:.2f}x lift; peak at pos {dom_pos})."
        )
        legend.append(
            {
                **vis,
                "utterance_frequency": round(utt_count / float(n), 4),
                "total_count": int(total_occurrences[sym]),
                "position_distribution": (pos_counts[sym] / max(pos_counts[sym].sum(), 1)).round(4).tolist(),
                "dominant_position": dom_pos,
                "top_attribute": attr_name,
                "top_value": val_label,
                "mi_bits": round(best_mi, 4),
                "all_attribute_mi_bits": {
                    (attribute_names[f] if f < len(attribute_names) else f"attr_{f}"): round(float(mis[f]), 4)
                    for f in range(num_factors)
                },
                "precision": round(precision, 4),
                "lift": round(lift, 3),
                "summary": summary_text,
            }
        )

    return legend


def analyze_homonym_locality_and_synonyms(
    factors: np.ndarray,
    greedy_messages: np.ndarray,
    sampled_messages_multi: np.ndarray | None = None,
    use_eos: bool = True,
    eos_token_id: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Quantify whether homonyms cluster nearby meanings and measure stochastic speaker synonymy.

    Args:
      factors: (N, F) integer attribute matrix.
      greedy_messages: (N, L) deterministic speaker table.
      sampled_messages_multi: optional (K, N, L) stochastic rollouts for synonymy analysis.
    """
    n, num_factors = factors.shape
    tuples, _ = canonicalize_messages(greedy_messages, use_eos=use_eos, eos_token_id=eos_token_id)

    msg_groups: dict[tuple[int, ...], list[int]] = {}
    for idx, tup in enumerate(tuples):
        msg_groups.setdefault(tup, []).append(idx)

    homonym_buckets = [idxs for idxs in msg_groups.values() if len(idxs) > 1]
    within_homonym_dists: list[float] = []
    for idxs in homonym_buckets:
        sub_f = factors[idxs[:32]]  # cap giant degenerate bucket safely
        dmat = pairwise_hamming_distance(sub_f)
        tri = dmat[np.triu_indices(len(sub_f), k=1)]
        if len(tri) > 0:
            within_homonym_dists.extend(tri.astype(np.float64).tolist())

    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(n, size=min(512, n), replace=False)
    rand_dmat = pairwise_hamming_distance(factors[sample_idx])
    rand_tri = rand_dmat[np.triu_indices(len(sample_idx), k=1)]
    random_pair_dist = float(np.mean(rand_tri)) if len(rand_tri) > 0 else float(num_factors)
    mean_homonym_dist = float(np.mean(within_homonym_dists)) if within_homonym_dists else 0.0

    # Top-5 most shared homonym messages for inspection
    top_homonyms = sorted(homonym_buckets, key=len, reverse=True)[:5]
    homonym_examples = []
    for bucket in top_homonyms:
        tup = tuples[bucket[0]]
        sub_f = factors[bucket]
        shared_attrs = [
            f for f in range(num_factors) if len(np.unique(sub_f[:, f])) == 1
        ]
        homonym_examples.append(
            {
                "message": list(tup),
                "num_meanings": len(bucket),
                "exact_shared_factor_indices": shared_attrs,
                "mean_pairwise_hamming": round(
                    float(np.mean(pairwise_hamming_distance(sub_f[:24])[np.triu_indices(min(24, len(sub_f)), k=1)])),
                    3,
                ),
            }
        )

    # Stochastic synonymy when K rollouts per meaning are provided
    stochastic_synonymy = 1.0
    synonym_examples: list[dict[str, Any]] = []
    if sampled_messages_multi is not None and sampled_messages_multi.ndim == 3:
        k_samples = sampled_messages_multi.shape[0]
        syn_counts: list[int] = []
        for obj_i in range(n):
            variants = {
                canonicalize_messages(
                    sampled_messages_multi[k_i, obj_i : obj_i + 1],
                    use_eos=use_eos,
                    eos_token_id=eos_token_id,
                )[0][0]
                for k_i in range(k_samples)
            }
            syn_counts.append(len(variants))
            if len(variants) >= 2 and len(synonym_examples) < 5:
                synonym_examples.append(
                    {
                        "object_index": obj_i,
                        "factors": factors[obj_i].tolist(),
                        "distinct_utterances": [list(v) for v in sorted(variants)[:4]],
                    }
                )
        stochastic_synonymy = float(np.mean(syn_counts))

    return {
        "num_distinct_messages": len(msg_groups),
        "num_homonym_messages": len(homonym_buckets),
        "mean_homonym_hamming_distance": round(mean_homonym_dist, 4),
        "random_pair_hamming_distance": round(random_pair_dist, 4),
        "homonym_locality_ratio": round(
            mean_homonym_dist / max(random_pair_dist, 1e-8), 4
        )
        if within_homonym_dists
        else 0.0,
        "stochastic_synonymy_mean": round(stochastic_synonymy, 4),
        "homonym_examples": homonym_examples,
        "synonym_examples": synonym_examples,
    }


def quantify_compositional_template_fit(
    factors: np.ndarray,
    messages: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    vocab_size: int,
    use_eos: bool = True,
    eos_token_id: int = 0,
) -> dict[str, Any]:
    """Quantify how much of an invented language is explained by simple compositional templates.

    Evaluates two interpretable compositional models trained ONLY on `(factors[train], messages[train])`
    and tested out-of-sample on `test_indices`:
      1. **Strict 1-Factor Slot Grammar (`single_factor_slot_acc`)**: Assigns each message position `j`
         its highest-MI single attribute `f*(j)` and predicts `argmax_w P(S_j = w | A_{f*} = v)`.
      2. **Additive Multi-Factor Template (`additive_template_acc` & `additive_entropy_explained_r2`)**:
         Multinomial logistic regression `P(S_j = w | x) = softmax(sum_f W_{j,f}[a_f])` using one-hot
         marginal attributes ONLY (zero conjunctive/holistic interaction features!).
    """
    n, num_factors = factors.shape
    max_len = messages.shape[1]
    cards = [int(factors[:, f].max()) + 1 for f in range(num_factors)]

    # Build pure additive one-hot design matrix X_add (N, sum(cards))
    blocks = []
    for f, card in enumerate(cards):
        oh = np.zeros((n, card), dtype=np.float32)
        oh[np.arange(n), factors[:, f]] = 1.0
        blocks.append(oh)
    x_add = np.concatenate(blocks, axis=1)

    clean_msgs = messages.copy()
    if use_eos:
        for i in range(n):
            hits = np.nonzero(clean_msgs[i] == eos_token_id)[0]
            if len(hits) > 0 and hits[0] + 1 < max_len:
                clean_msgs[i, hits[0] + 1 :] = eos_token_id

    x_tr, x_te = x_add[train_indices], x_add[test_indices]
    f_tr, f_te = factors[train_indices], factors[test_indices]
    m_tr, m_te = clean_msgs[train_indices], clean_msgs[test_indices]

    slot_accs: list[float] = []
    add_accs: list[float] = []
    r2_per_pos: list[float] = []
    best_factor_per_pos: list[int] = []

    exact_add_preds = np.zeros_like(m_te)
    exact_slot_preds = np.zeros_like(m_te)

    for j in range(max_len):
        y_tr = m_tr[:, j]
        y_te = m_te[:, j]

        # 1. Strict 1-factor slot rule
        mis = [discrete_mutual_information_bits(y_tr, f_tr[:, f]) for f in range(num_factors)]
        f_star = int(np.argmax(mis))
        best_factor_per_pos.append(f_star)
        lookup = np.zeros(cards[f_star], dtype=np.int64)
        for v in range(cards[f_star]):
            sub_y = y_tr[f_tr[:, f_star] == v]
            if len(sub_y) > 0:
                lookup[v] = int(np.argmax(np.bincount(sub_y, minlength=vocab_size)))
        pred_slot = lookup[f_te[:, f_star]]
        exact_slot_preds[:, j] = pred_slot
        slot_accs.append(float(np.mean(pred_slot == y_te)))

        # 2. Additive multi-factor linear template (no interaction terms)
        unq = np.unique(y_tr)
        h_marginal_bits = discrete_entropy_bits(y_te)
        if len(unq) <= 1 or h_marginal_bits < 1e-9:
            pred_add = np.full_like(y_te, unq[0] if len(unq) == 1 else 0)
            exact_add_preds[:, j] = pred_add
            add_accs.append(float(np.mean(pred_add == y_te)))
            r2_per_pos.append(1.0)
            continue

        clf = LogisticRegression(max_iter=300)
        clf.fit(x_tr, y_tr)
        pred_add = clf.predict(x_te)
        exact_add_preds[:, j] = pred_add
        add_accs.append(float(np.mean(pred_add == y_te)))

        probs = clf.predict_proba(x_te)
        cls_to_col = {int(c): idx for idx, c in enumerate(clf.classes_)}
        nll_bits_list: list[float] = []
        for row_i, true_tok in enumerate(y_te.tolist()):
            col = cls_to_col.get(int(true_tok))
            p = float(probs[row_i, col]) if col is not None else (1.0 / float(vocab_size))
            nll_bits_list.append(-float(np.log2(max(p, 1e-9))))
        cond_ent_bits = float(np.mean(nll_bits_list))
        pseudo_r2 = max(0.0, 1.0 - (cond_ent_bits / h_marginal_bits))
        r2_per_pos.append(pseudo_r2)

    return {
        "single_factor_slot_token_acc": round(float(np.mean(slot_accs)), 4),
        "single_factor_exact_msg_acc": round(float(np.mean(np.all(exact_slot_preds == m_te, axis=1))), 4),
        "additive_template_token_acc": round(float(np.mean(add_accs)), 4),
        "additive_template_exact_msg_acc": round(float(np.mean(np.all(exact_add_preds == m_te, axis=1))), 4),
        "additive_entropy_explained_r2": round(float(np.mean(r2_per_pos)), 4),
        "per_position_additive_r2": [round(x, 4) for x in r2_per_pos],
        "best_single_factor_per_position": best_factor_per_pos,
    }


def compare_languages_across_seeds(
    message_tables: list[np.ndarray],
    vocab_size: int,
    use_eos: bool = True,
    eos_token_id: int = 0,
    max_rsa_samples: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare emergent languages invented across independent seeds via RSA and Hungarian symbol alignment.

    Measures:
      1. `raw_token_agreement`: direct token match rate between seeds (expected ~1/V due to arbitrary naming).
      2. `hungarian_aligned_token_agreement`: token match rate after optimal 1-to-1 vocabulary relabelling.
      3. `message_space_rsa_spearman`: Representational Similarity Analysis (Spearman correlation between
         pairwise Levenshtein distance matrices of Seed A and Seed B over the exact same objects!).
    """
    num_seeds = len(message_tables)
    if num_seeds < 2:
        return {
            "num_seeds": num_seeds,
            "raw_token_agreement": 1.0,
            "hungarian_aligned_token_agreement": 1.0,
            "message_space_rsa_spearman": 1.0,
        }

    n = message_tables[0].shape[0]
    rng = np.random.default_rng(seed)
    sub_idx = np.sort(rng.choice(n, size=min(max_rsa_samples, n), replace=False))

    dist_vecs: list[np.ndarray] = []
    for tbl in message_tables:
        sub_m = tbl[sub_idx].astype(np.int64)
        eff_l = extract_effective_message_lengths(sub_m, use_eos=use_eos, eos_token_id=eos_token_id)
        dist_vecs.append(pairwise_levenshtein_condensed(sub_m, eff_l))

    raw_matches: list[float] = []
    aligned_matches: list[float] = []
    rsa_corrs: list[float] = []

    for i in range(num_seeds - 1):
        for j in range(i + 1, num_seeds):
            m_a = message_tables[i]
            m_b = message_tables[j]
            raw_matches.append(float(np.mean(m_a == m_b)))

            # Build V x V co-occurrence matrix and find optimal 1-to-1 Hungarian symbol permutation
            cooc = np.zeros((vocab_size, vocab_size), dtype=np.int64)
            flat_a = m_a.ravel()
            flat_b = m_b.ravel()
            np.add.at(cooc, (flat_a, flat_b), 1)
            row_ind, col_ind = linear_sum_assignment(-cooc)
            aligned_rate = float(cooc[row_ind, col_ind].sum()) / float(flat_a.size)
            aligned_matches.append(aligned_rate)

            if np.std(dist_vecs[i]) > 1e-12 and np.std(dist_vecs[j]) > 1e-12:
                rho, _ = spearmanr(dist_vecs[i], dist_vecs[j])
                rsa_corrs.append(0.0 if np.isnan(rho) else float(rho))
            else:
                rsa_corrs.append(0.0)

    return {
        "num_seeds": num_seeds,
        "raw_token_agreement": round(float(np.mean(raw_matches)), 4),
        "hungarian_aligned_token_agreement": round(float(np.mean(aligned_matches)), 4),
        "message_space_rsa_spearman": round(float(np.mean(rsa_corrs)), 4),
    }
