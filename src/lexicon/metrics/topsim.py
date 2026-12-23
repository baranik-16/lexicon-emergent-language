"""Topographic Similarity (TopSim): correlation between meaning and message distance spaces."""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr


@numba.njit(cache=True)
def _levenshtein_1d(seq_a: np.ndarray, len_a: int, seq_b: np.ndarray, len_b: int) -> int:
    """Compute exact Levenshtein edit distance between two integer prefix sequences."""
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = np.arange(len_b + 1, dtype=np.int32)
    curr = np.zeros(len_b + 1, dtype=np.int32)
    for i in range(1, len_a + 1):
        curr[0] = i
        tok_a = seq_a[i - 1]
        for j in range(1, len_b + 1):
            cost = 0 if tok_a == seq_b[j - 1] else 1
            del_cost = prev[j] + 1
            ins_cost = curr[j - 1] + 1
            sub_cost = prev[j - 1] + cost
            best = del_cost if del_cost < ins_cost else ins_cost
            curr[j] = sub_cost if sub_cost < best else best
        for j in range(len_b + 1):
            prev[j] = curr[j]
    return int(prev[len_b])


@numba.njit(cache=True)
def pairwise_levenshtein_condensed(messages: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Return condensed upper-triangular (i < j) Levenshtein edit distances for N messages."""
    n = messages.shape[0]
    num_pairs = n * (n - 1) // 2
    out = np.empty(num_pairs, dtype=np.float64)
    cursor = 0
    for i in range(n - 1):
        len_i = int(lengths[i])
        row_i = messages[i]
        for j in range(i + 1, n):
            out[cursor] = float(_levenshtein_1d(row_i, len_i, messages[j], int(lengths[j])))
            cursor += 1
    return out


def extract_effective_message_lengths(
    messages: np.ndarray,
    use_eos: bool = False,
    eos_token_id: int = 0,
) -> np.ndarray:
    """Compute effective content length (excluding EOS and post-EOS tokens) per message."""
    n, max_len = messages.shape
    if not use_eos:
        return np.full(n, max_len, dtype=np.int32)

    lengths = np.full(n, max_len, dtype=np.int32)
    for i in range(n):
        eos_positions = np.nonzero(messages[i] == eos_token_id)[0]
        if len(eos_positions) > 0:
            lengths[i] = int(eos_positions[0])
    return lengths


def compute_topographic_similarity(
    meanings: np.ndarray,
    messages: np.ndarray,
    meaning_metric: str = "hamming",
    use_eos: bool = False,
    eos_token_id: int = 0,
    max_samples: int | None = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Topographic Similarity (Spearman rho between pairwise meaning and message distances).

    Follows Brighton & Kirby (2006) and Lazaridou et al. (2018):
      - `meaning_metric='hamming'`: unnormalized/normalized Hamming distance over discrete factor vectors.
      - `meaning_metric='cosine'`: cosine distance over continuous embeddings (e.g., Tier B ResNet-50).
      - Message distance: exact Levenshtein edit distance over active pre-EOS symbol sequences.
      - Zero-variance edge cases (e.g., degenerate single-message collapse) return `topsim = 0.0`
        with `is_degenerate = True` rather than propagating NaNs.
    """
    if meanings.shape[0] != messages.shape[0]:
        raise ValueError("meanings and messages must share the same first dimension N.")
    n = meanings.shape[0]
    if n < 3:
        return {"topsim": 0.0, "topsim_pvalue": 1.0, "is_degenerate": True, "num_pairs": 0}

    if max_samples is not None and n > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_samples, replace=False))
        meanings_sub = meanings[idx]
        messages_sub = messages[idx]
    else:
        meanings_sub = meanings
        messages_sub = messages

    if meaning_metric == "hamming":
        # scipy pdist('hamming') returns fraction of differing coordinates; multiply by D for exact count
        meaning_dists = pdist(meanings_sub, metric="hamming") * float(meanings_sub.shape[1])
    elif meaning_metric in {"cosine", "euclidean"}:
        meaning_dists = pdist(meanings_sub.astype(np.float64), metric=meaning_metric)
    else:
        raise ValueError(f"Unsupported meaning_metric: {meaning_metric}")

    eff_lengths = extract_effective_message_lengths(
        messages_sub, use_eos=use_eos, eos_token_id=eos_token_id
    )
    msg_dists = pairwise_levenshtein_condensed(messages_sub.astype(np.int64), eff_lengths)

    if np.std(meaning_dists) < 1e-12 or np.std(msg_dists) < 1e-12:
        return {
            "topsim": 0.0,
            "topsim_pvalue": 1.0,
            "is_degenerate": True,
            "num_pairs": int(len(msg_dists)),
        }

    corr, pval = spearmanr(meaning_dists, msg_dists)
    if np.isnan(corr):
        return {
            "topsim": 0.0,
            "topsim_pvalue": 1.0,
            "is_degenerate": True,
            "num_pairs": int(len(msg_dists)),
        }

    return {
        "topsim": float(corr),
        "topsim_pvalue": float(pval),
        "is_degenerate": False,
        "num_pairs": int(len(msg_dists)),
    }
