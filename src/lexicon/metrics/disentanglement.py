"""Positional (posdis), Bag-of-Symbols (bosdis) Disentanglement, and Mutual Information matrices."""

from __future__ import annotations

from typing import Any

import numpy as np


def discrete_entropy_bits(values: np.ndarray) -> float:
    """Compute discrete Shannon entropy H(X) in bits (log base 2)."""
    if values.size == 0:
        return 0.0
    _, counts = np.unique(values, return_counts=True)
    probs = counts.astype(np.float64) / float(values.size)
    probs = probs[probs > 0]
    val = float(-np.sum(probs * np.log2(probs)))
    return 0.0 if abs(val) < 1e-12 else val


def discrete_mutual_information_bits(x: np.ndarray, y: np.ndarray) -> float:
    """Compute discrete mutual information I(X; Y) = H(X) + H(Y) - H(X, Y) in bits."""
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1D arrays of equal length.")
    if x.size == 0:
        return 0.0
    hx = discrete_entropy_bits(x)
    hy = discrete_entropy_bits(y)
    if hx < 1e-12 or hy < 1e-12:
        return 0.0

    # Pack integer pair keys safely without collisions
    _, x_inv = np.unique(x, return_inverse=True)
    y_unq, y_inv = np.unique(y, return_inverse=True)
    joint_keys = x_inv.astype(np.int64) * int(len(y_unq) + 1) + y_inv.astype(np.int64)
    hxy = discrete_entropy_bits(joint_keys)
    return float(max(0.0, hx + hy - hxy))


def compute_mi_and_posdis(
    factors: np.ndarray,
    messages: np.ndarray,
    use_eos: bool = False,
    eos_token_id: int = 0,
) -> dict[str, Any]:
    """Compute position-by-attribute Mutual Information matrix and Positional Disentanglement (posdis).

    Follows Chaabouni et al. (2020, ACL 'Compositionality and Generalization in Emergent Languages'):
      For each non-constant message position j with H(S_j) > 0:
        posdis_j = (I(S_j; A_{f1}) - I(S_j; A_{f2})) / H(S_j)
      where f1, f2 are the two attributes having highest MI with symbol S_j.
      Overall `posdis` averages `posdis_j` over all non-constant positions (returns 0.0 if all constant).
    """
    if factors.ndim != 2 or messages.ndim != 2 or factors.shape[0] != messages.shape[0]:
        raise ValueError("factors (N, F) and messages (N, L) must be 2D with matching N.")

    n, num_factors = factors.shape
    max_len = messages.shape[1]

    # Mask tokens strictly after first EOS to a single pad sentinel (-1) so post-EOS noise cannot inflate MI
    clean_msgs = messages.astype(np.int64).copy()
    if use_eos:
        for i in range(n):
            eos_hits = np.nonzero(clean_msgs[i] == eos_token_id)[0]
            if len(eos_hits) > 0 and eos_hits[0] + 1 < max_len:
                clean_msgs[i, eos_hits[0] + 1 :] = -1

    mi_matrix = np.zeros((max_len, num_factors), dtype=np.float64)
    nmi_matrix = np.zeros((max_len, num_factors), dtype=np.float64)
    attr_entropies = np.array(
        [discrete_entropy_bits(factors[:, f]) for f in range(num_factors)],
        dtype=np.float64,
    )
    pos_entropies = np.zeros(max_len, dtype=np.float64)

    pos_scores: list[float] = []
    for j in range(max_len):
        sym_col = clean_msgs[:, j]
        h_sj = discrete_entropy_bits(sym_col)
        pos_entropies[j] = h_sj
        for f in range(num_factors):
            mi_val = discrete_mutual_information_bits(sym_col, factors[:, f])
            mi_matrix[j, f] = mi_val
            nmi_matrix[j, f] = mi_val / attr_entropies[f] if attr_entropies[f] > 1e-12 else 0.0

        if h_sj > 1e-9 and num_factors >= 2:
            sorted_mi = np.sort(mi_matrix[j])[::-1]
            pos_scores.append(float((sorted_mi[0] - sorted_mi[1]) / h_sj))

    posdis = float(np.mean(pos_scores)) if pos_scores else 0.0
    return {
        "posdis": posdis,
        "active_positions": len(pos_scores),
        "mi_matrix": mi_matrix,
        "nmi_matrix": nmi_matrix,
        "position_entropies": pos_entropies,
        "attribute_entropies": attr_entropies,
    }


def compute_bosdis(
    factors: np.ndarray,
    messages: np.ndarray,
    vocab_size: int,
    use_eos: bool = False,
    eos_token_id: int = 0,
) -> dict[str, Any]:
    """Compute Bag-of-Symbols Disentanglement (bosdis) per Chaabouni et al. (2020).

    Order-invariant counterpart to `posdis`: for each symbol w in {0..V-1} whose per-message count
    distribution N_w has H(N_w) > 0, compute `(I(N_w; A_{f1}) - I(N_w; A_{f2})) / H(N_w)` and
    average across active non-constant vocabulary symbols.
    """
    if factors.ndim != 2 or messages.ndim != 2 or factors.shape[0] != messages.shape[0]:
        raise ValueError("factors (N, F) and messages (N, L) must be 2D with matching N.")

    n, num_factors = factors.shape
    if num_factors < 2:
        return {"bosdis": 0.0, "active_bos_symbols": 0, "symbol_mi_matrix": np.zeros((vocab_size, num_factors))}

    counts = np.zeros((n, vocab_size), dtype=np.int32)
    for i in range(n):
        row = messages[i]
        if use_eos:
            eos_hits = np.nonzero(row == eos_token_id)[0]
            if len(eos_hits) > 0:
                row = row[: eos_hits[0]]  # exclude EOS and post-EOS tokens from content bag
        for tok in row:
            t = int(tok)
            if 0 <= t < vocab_size:
                counts[i, t] += 1

    symbol_mi = np.zeros((vocab_size, num_factors), dtype=np.float64)
    sym_scores: list[float] = []
    for w in range(vocab_size):
        if use_eos and w == eos_token_id:
            continue
        col_w = counts[:, w]
        h_nw = discrete_entropy_bits(col_w)
        if h_nw <= 1e-9:
            continue
        for f in range(num_factors):
            symbol_mi[w, f] = discrete_mutual_information_bits(col_w, factors[:, f])
        sorted_mi = np.sort(symbol_mi[w])[::-1]
        sym_scores.append(float((sorted_mi[0] - sorted_mi[1]) / h_nw))

    bosdis = float(np.mean(sym_scores)) if sym_scores else 0.0
    return {
        "bosdis": bosdis,
        "active_bos_symbols": len(sym_scores),
        "symbol_mi_matrix": symbol_mi,
    }
