"""Language compositionality, information-theoretic, and interoperability metrics."""

from lexicon.metrics.analyzer import (
    analyze_language,
    build_message_meaning_matrix,
    generate_synthetic_benchmark_languages,
)
from lexicon.metrics.crossplay import evaluate_crossplay_pairs, summarize_crossplay_matrix
from lexicon.metrics.disentanglement import (
    compute_bosdis,
    compute_mi_and_posdis,
    discrete_entropy_bits,
    discrete_mutual_information_bits,
)
from lexicon.metrics.information import canonicalize_messages, compute_lexicon_information_metrics
from lexicon.metrics.topsim import (
    compute_topographic_similarity,
    extract_effective_message_lengths,
    pairwise_levenshtein_condensed,
)

__all__ = [
    "analyze_language",
    "build_message_meaning_matrix",
    "canonicalize_messages",
    "compute_bosdis",
    "compute_lexicon_information_metrics",
    "compute_mi_and_posdis",
    "compute_topographic_similarity",
    "discrete_entropy_bits",
    "discrete_mutual_information_bits",
    "evaluate_crossplay_pairs",
    "extract_effective_message_lengths",
    "generate_synthetic_benchmark_languages",
    "pairwise_levenshtein_condensed",
    "summarize_crossplay_matrix",
]
