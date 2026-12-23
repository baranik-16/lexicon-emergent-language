"""Cross-play interoperability evaluation across independent runs or population members."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def summarize_crossplay_matrix(matrix: np.ndarray) -> dict[str, Any]:
    """Summarize an (N_speakers, N_listeners) accuracy matrix into self-play and cross-play statistics."""
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D cross-play matrix, got shape {matrix.shape}")
    n_spk, n_lst = matrix.shape
    if n_spk == 0 or n_lst == 0:
        raise ValueError("Cross-play matrix must be non-empty.")

    if n_spk == n_lst and n_spk > 1:
        diag = np.diag(matrix)
        off_mask = ~np.eye(n_spk, dtype=bool)
        off_vals = matrix[off_mask]
        self_play_mean = float(np.mean(diag))
        self_play_std = float(np.std(diag))
        cross_play_mean = float(np.mean(off_vals))
        cross_play_std = float(np.std(off_vals))
        speaker_clarity = [
            float(np.mean(np.delete(matrix[i], i))) for i in range(n_spk)
        ]
        listener_flexibility = [
            float(np.mean(np.delete(matrix[:, j], j))) for j in range(n_lst)
        ]
    else:
        self_play_mean = float(np.mean(np.diag(matrix))) if n_spk == n_lst else float(np.mean(matrix))
        self_play_std = 0.0
        cross_play_mean = float(np.mean(matrix))
        cross_play_std = float(np.std(matrix))
        speaker_clarity = np.mean(matrix, axis=1).tolist()
        listener_flexibility = np.mean(matrix, axis=0).tolist()

    interop_ratio = cross_play_mean / max(self_play_mean, 1e-8)
    generalization_gap = self_play_mean - cross_play_mean

    return {
        "matrix": matrix.tolist(),
        "num_speakers": n_spk,
        "num_listeners": n_lst,
        "self_play_mean": self_play_mean,
        "self_play_std": self_play_std,
        "cross_play_mean": cross_play_mean,
        "cross_play_std": cross_play_std,
        "interoperability_ratio": float(interop_ratio),
        "self_minus_cross_gap": float(generalization_gap),
        "speaker_clarity": speaker_clarity,
        "listener_flexibility": listener_flexibility,
    }


def evaluate_crossplay_pairs(
    speakers: list[Any],
    listeners: list[Any],
    pair_eval_fn: Callable[[Any, Any], float],
) -> dict[str, Any]:
    """Evaluate every (speaker_i, listener_j) pair via `pair_eval_fn` and summarize interoperability."""
    mat = np.zeros((len(speakers), len(listeners)), dtype=np.float64)
    for i, spk in enumerate(speakers):
        for j, lst in enumerate(listeners):
            mat[i, j] = float(pair_eval_fn(spk, lst))
    return summarize_crossplay_matrix(mat)
