"""Entropy, vocabulary usage, Zipfian diagnostics, and synonymy/homonymy ambiguity metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr

from lexicon.metrics.disentanglement import discrete_entropy_bits, discrete_mutual_information_bits


def canonicalize_messages(
    messages: np.ndarray,
    use_eos: bool = False,
    eos_token_id: int = 0,
) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Convert (N, L) integer messages into canonical active token tuples and content lengths."""
    n, max_len = messages.shape
    tuples: list[tuple[int, ...]] = []
    content_lengths = np.zeros(n, dtype=np.int32)

    for i in range(n):
        row = messages[i]
        if use_eos:
            eos_hits = np.nonzero(row == eos_token_id)[0]
            if len(eos_hits) > 0:
                prefix = tuple(int(x) for x in row[: eos_hits[0]])
                tuples.append(prefix)
                content_lengths[i] = int(eos_hits[0])
                continue
        tuples.append(tuple(int(x) for x in row[:max_len]))
        content_lengths[i] = max_len

    return tuples, content_lengths


def compute_lexicon_information_metrics(
    messages: np.ndarray,
    vocab_size: int,
    meaning_ids: np.ndarray | None = None,
    use_eos: bool = False,
    eos_token_id: int = 0,
) -> dict[str, Any]:
    """Compute message entropy, vocabulary usage, average length, Zipf fit, synonymy, and homonymy."""
    n = messages.shape[0]
    if n == 0:
        raise ValueError("Cannot compute lexicon metrics on empty message table.")

    if meaning_ids is None:
        meaning_ids = np.arange(n, dtype=np.int64)
    else:
        meaning_ids = np.asarray(meaning_ids, dtype=np.int64)

    msg_tuples, content_lengths = canonicalize_messages(
        messages, use_eos=use_eos, eos_token_id=eos_token_id
    )

    # Map canonical message tuples to integer IDs
    msg_vocab_map: dict[tuple[int, ...], int] = {}
    msg_ids = np.empty(n, dtype=np.int64)
    for i, tup in enumerate(msg_tuples):
        m_id = msg_vocab_map.get(tup)
        if m_id is None:
            m_id = len(msg_vocab_map)
            msg_vocab_map[tup] = m_id
        msg_ids[i] = m_id

    distinct_messages = len(msg_vocab_map)
    distinct_meanings = int(len(np.unique(meaning_ids)))

    msg_entropy = discrete_entropy_bits(msg_ids)
    meaning_entropy = discrete_entropy_bits(meaning_ids)
    mi_meaning_msg = discrete_mutual_information_bits(meaning_ids, msg_ids)
    cond_meaning_given_msg = max(0.0, meaning_entropy - mi_meaning_msg)
    norm_msg_entropy = msg_entropy / np.log2(distinct_meanings) if distinct_meanings > 1 else 0.0

    # Symbol frequency & active vocabulary usage
    sym_counts = np.zeros(vocab_size, dtype=np.int64)
    for tup in msg_tuples:
        for tok in tup:
            if 0 <= tok < vocab_size:
                sym_counts[tok] += 1

    content_vocab_denom = max(1, vocab_size - (1 if use_eos else 0))
    if use_eos and 0 <= eos_token_id < vocab_size:
        active_symbols = int(np.sum(np.delete(sym_counts, eos_token_id) > 0))
    else:
        active_symbols = int(np.sum(sym_counts > 0))
    vocab_usage = float(active_symbols) / float(content_vocab_denom)

    # Zipf rank-frequency regression (log10 freq vs log10 rank) over active symbols
    nonzero_freqs = np.sort(sym_counts[sym_counts > 0])[::-1].astype(np.float64)
    if len(nonzero_freqs) >= 2 and np.std(nonzero_freqs) > 0:
        ranks = np.arange(1, len(nonzero_freqs) + 1, dtype=np.float64)
        log_r = np.log10(ranks)
        log_f = np.log10(nonzero_freqs)
        slope, intercept = np.polyfit(log_r, log_f, deg=1)
        pred = slope * log_r + intercept
        ss_res = float(np.sum((log_f - pred) ** 2))
        ss_tot = float(np.sum((log_f - np.mean(log_f)) ** 2))
        zipf_slope = float(-slope)
        zipf_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    else:
        zipf_slope = 0.0
        zipf_r2 = 0.0

    # Zipf brevity / length-frequency check across distinct messages
    _, msg_occurrence_counts = np.unique(msg_ids, return_counts=True)
    unique_msg_lengths = np.array([len(t) for t in msg_vocab_map], dtype=np.float64)
    if len(unique_msg_lengths) >= 3 and np.std(unique_msg_lengths) > 1e-9 and np.std(msg_occurrence_counts) > 1e-9:
        brev_corr, _ = spearmanr(msg_occurrence_counts, unique_msg_lengths)
        length_freq_corr = 0.0 if np.isnan(brev_corr) else float(brev_corr)
    else:
        length_freq_corr = 0.0

    # Ambiguity: Synonymy (distinct messages per meaning) & Homonymy (distinct meanings per message)
    meaning_to_msgs: dict[int, set[int]] = {}
    msg_to_meanings: dict[int, set[int]] = {}
    for x_id, m_id in zip(meaning_ids.tolist(), msg_ids.tolist(), strict=True):
        meaning_to_msgs.setdefault(x_id, set()).add(m_id)
        msg_to_meanings.setdefault(m_id, set()).add(x_id)

    synonymy = float(np.mean([len(s) for s in meaning_to_msgs.values()]))
    homonymy = float(np.mean([len(s) for s in msg_to_meanings.values()]))
    collision_rate = float(max(0.0, 1.0 - (distinct_messages / max(distinct_meanings, 1))))

    # Active emitted length (when EOS is used and emitted prior to max_len, step count includes EOS step)
    emitted_steps = np.where(
        use_eos & (content_lengths < messages.shape[1]),
        content_lengths + 1,
        content_lengths,
    )

    return {
        "message_entropy_bits": float(msg_entropy),
        "normalized_message_entropy": float(norm_msg_entropy),
        "mutual_info_meaning_message_bits": float(mi_meaning_msg),
        "conditional_meaning_entropy_bits": float(cond_meaning_given_msg),
        "active_symbols": active_symbols,
        "vocab_usage": vocab_usage,
        "distinct_messages": distinct_messages,
        "distinct_meanings": distinct_meanings,
        "mean_content_length": float(np.mean(content_lengths)),
        "mean_emitted_length": float(np.mean(emitted_steps)),
        "std_content_length": float(np.std(content_lengths)),
        "zipf_slope": zipf_slope,
        "zipf_r2": zipf_r2,
        "length_frequency_spearman": length_freq_corr,
        "synonymy_msgs_per_meaning": synonymy,
        "homonymy_meanings_per_msg": homonymy,
        "collision_rate": collision_rate,
        "symbol_frequencies": sym_counts.tolist(),
    }
