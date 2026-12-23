"""Tier A procedural attribute-value meaning space generator and utilities."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

ATTRIBUTE_CATALOG: list[tuple[str, list[str]]] = [
    (
        "shape",
        [
            "circle",
            "triangle",
            "square",
            "diamond",
            "hexagon",
            "star",
            "pentagon",
            "cross",
            "arch",
            "oval",
        ],
    ),
    (
        "color",
        [
            "crimson",
            "amber",
            "emerald",
            "cobalt",
            "violet",
            "teal",
            "coral",
            "ochre",
            "indigo",
            "mint",
        ],
    ),
    (
        "pattern",
        [
            "solid",
            "striped",
            "dotted",
            "checkered",
            "ringed",
            "hatched",
            "chevron",
            "grid",
            "wavy",
            "split",
        ],
    ),
    (
        "size",
        [
            "tiny",
            "small",
            "compact",
            "medium",
            "broad",
            "large",
            "tall",
            "wide",
            "grand",
            "giant",
        ],
    ),
    (
        "texture",
        [
            "matte",
            "glossy",
            "grainy",
            "ribbed",
            "woven",
            "brushed",
            "etched",
            "frosted",
            "velvet",
            "metallic",
        ],
    ),
    (
        "border",
        [
            "none",
            "thin",
            "bold",
            "double",
            "dashed",
            "beveled",
            "glowing",
            "notched",
            "framed",
            "serrated",
        ],
    ),
]


@dataclass(frozen=True)
class TierADataset:
    """Procedural symbolic objects with exact ground-truth factor structure."""

    num_attributes: int
    num_values: int
    factors: np.ndarray  # shape (N, F), int64 in [0, V-1]
    one_hot: np.ndarray  # shape (N, F * V), float32
    object_ids: np.ndarray  # shape (N,), int64
    attribute_names: list[str]
    value_names: list[list[str]]
    seed: int

    @property
    def num_objects(self) -> int:
        return int(self.factors.shape[0])

    @property
    def input_dim(self) -> int:
        return int(self.one_hot.shape[1])

    def describe_object(self, idx: int) -> dict[str, Any]:
        """Return a structured attribute-card dictionary for UI and interpretability."""
        row = self.factors[idx]
        attrs = {
            self.attribute_names[f]: self.value_names[f][int(row[f])]
            for f in range(self.num_attributes)
        }
        label = " ".join(attrs.values())
        return {
            "object_id": int(self.object_ids[idx]),
            "factors": [int(v) for v in row],
            "attributes": attrs,
            "label": label,
        }


def generate_tier_a(
    num_attributes: int = 4,
    num_values: int = 8,
    seed: int = 42,
) -> TierADataset:
    """Deterministically generate all V^F attribute-value objects and concatenated one-hots."""
    if num_attributes < 1 or num_values < 2:
        raise ValueError(f"Expected F>=1 and V>=2, got F={num_attributes}, V={num_values}")

    rng = np.random.default_rng(seed)
    all_tuples = np.array(
        list(product(range(num_values), repeat=num_attributes)),
        dtype=np.int64,
    )
    # Deterministic seeded permutation of object ordering so index position never leaks factor values
    perm = rng.permutation(len(all_tuples))
    factors = all_tuples[perm]
    num_objects = factors.shape[0]

    one_hot = np.zeros((num_objects, num_attributes * num_values), dtype=np.float32)
    offsets = np.arange(num_attributes, dtype=np.int64) * num_values
    col_indices = factors + offsets[None, :]
    row_indices = np.arange(num_objects, dtype=np.int64)[:, None]
    one_hot[row_indices, col_indices] = 1.0

    attr_names: list[str] = []
    val_names: list[list[str]] = []
    for f in range(num_attributes):
        if f < len(ATTRIBUTE_CATALOG):
            base_attr, catalog_vals = ATTRIBUTE_CATALOG[f]
            attr_names.append(base_attr)
            if num_values <= len(catalog_vals):
                val_names.append(catalog_vals[:num_values])
            else:
                extra = [f"{base_attr}_{v}" for v in range(len(catalog_vals), num_values)]
                val_names.append(catalog_vals + extra)
        else:
            attr_name = f"factor_{f + 1}"
            attr_names.append(attr_name)
            val_names.append([f"val_{v}" for v in range(num_values)])

    return TierADataset(
        num_attributes=num_attributes,
        num_values=num_values,
        factors=factors,
        one_hot=one_hot,
        object_ids=np.arange(num_objects, dtype=np.int64),
        attribute_names=attr_names,
        value_names=val_names,
        seed=seed,
    )


def pairwise_hamming_distance(factors_a: np.ndarray, factors_b: np.ndarray | None = None) -> np.ndarray:
    """Compute factor-level Hamming distance matrix (number of differing attributes)."""
    if factors_b is None:
        factors_b = factors_a
    if factors_a.ndim != 2 or factors_b.ndim != 2 or factors_a.shape[1] != factors_b.shape[1]:
        raise ValueError("Inputs must be 2D factor arrays with matching attribute dimension F.")
    return (factors_a[:, None, :] != factors_b[None, :, :]).sum(axis=-1).astype(np.int32)
