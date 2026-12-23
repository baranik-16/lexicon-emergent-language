"""Compositional, pair-holdout, and species-disjoint data splits with zero leakage guarantees."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lexicon.data.tier_a import TierADataset


@dataclass(frozen=True)
class TierASplits:
    """Disjoint index partitions over a TierADataset."""

    dataset: TierADataset
    train_idx: np.ndarray  # 80% combinations
    val_idx: np.ndarray  # 10% validation combinations (for tuning & early stopping)
    test_idx: np.ndarray  # 10% held-out combinations (never touched during tuning)
    split_mode: str  # "compositional" or "hard_pairs"
    seed: int

    def get_indices(self, split: str) -> np.ndarray:
        mapping = {
            "train": self.train_idx,
            "val": self.val_idx,
            "test": self.test_idx,
        }
        if split not in mapping:
            raise KeyError(f"Unknown split '{split}'; expected one of {list(mapping)}")
        return mapping[split]


@dataclass(frozen=True)
class TierBSplits:
    """Loaded CUB-200-2011 embeddings and metadata partitioned by disjoint bird species."""

    embeddings: np.ndarray  # (N_img, 2048) float32 in memory for fast training
    image_ids: np.ndarray  # (N_img,) int64
    image_class_idx: np.ndarray  # (N_img,) int64 in [0..199]
    class_factors: np.ndarray  # (200, G) int64
    class_names: list[str]
    selected_groups: list[str]
    group_value_names: list[list[str]]
    train_classes: np.ndarray
    val_classes: np.ndarray
    test_classes: np.ndarray
    class_to_images: dict[int, np.ndarray]

    @property
    def input_dim(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def num_factors(self) -> int:
        return int(self.class_factors.shape[1])

    def get_classes(self, split: str) -> np.ndarray:
        mapping = {
            "train": self.train_classes,
            "val": self.val_classes,
            "test": self.test_classes,
        }
        if split not in mapping:
            raise KeyError(f"Unknown split '{split}'; expected one of {list(mapping)}")
        return mapping[split]

    def describe_class(self, class_idx: int) -> dict[str, Any]:
        """Return a licence-safe attribute card description for a bird species (no raw photos)."""
        row = self.class_factors[class_idx]
        attrs = {
            self.selected_groups[g].replace("has_", ""): self.group_value_names[g][int(row[g])]
            for g in range(len(self.selected_groups))
        }
        pretty_name = self.class_names[class_idx].replace("_", " ")
        return {
            "class_id": int(class_idx),
            "species_name": pretty_name,
            "factors": [int(v) for v in row],
            "attributes": attrs,
            "label": pretty_name,
        }


def _has_full_marginal_coverage(factors: np.ndarray, num_values: int) -> bool:
    """Check that every individual factor-value (f, v) occurs at least once in `factors`."""
    for f in range(factors.shape[1]):
        present = np.unique(factors[:, f])
        if len(present) < num_values:
            return False
    return True


def build_tier_a_splits(
    dataset: TierADataset,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 2026,
    mode: str = "compositional",
) -> TierASplits:
    """Partition Tier A meaning space into disjoint train, val, and compositional test splits.

    Modes:
      - 'compositional': 80% / 10% / 10% uniform random hold-out of full attribute tuples,
        verified so every marginal attribute value appears in train.
      - 'hard_pairs': holds out all objects where factor_0 == factor_1 into `test` (unseen
        attribute-value pairs), and splits the remaining objects into `train` and `val`.
    """
    n = dataset.num_objects
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Invalid train/val ratios; must satisfy 0 < train, val and train + val < 1.")

    if mode == "compositional":
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        for attempt in range(50):
            rng = np.random.default_rng(seed + attempt)
            perm = rng.permutation(n).astype(np.int64)
            train_idx = np.sort(perm[:n_train])
            val_idx = np.sort(perm[n_train : n_train + n_val])
            test_idx = np.sort(perm[n_train + n_val :])
            if _has_full_marginal_coverage(dataset.factors[train_idx], dataset.num_values):
                return TierASplits(
                    dataset=dataset,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    test_idx=test_idx,
                    split_mode="compositional",
                    seed=seed,
                )
        raise RuntimeError("Could not achieve full marginal attribute coverage in Tier A train split.")

    if mode == "hard_pairs":
        if dataset.num_attributes < 2:
            raise ValueError("hard_pairs split requires at least 2 attributes.")
        pair_holdout_mask = dataset.factors[:, 0] == dataset.factors[:, 1]
        test_idx = np.nonzero(pair_holdout_mask)[0].astype(np.int64)
        remaining_idx = np.nonzero(~pair_holdout_mask)[0].astype(np.int64)

        rng = np.random.default_rng(seed)
        rem_perm = rng.permutation(remaining_idx)
        n_val = max(1, int(round(n * val_ratio)))
        val_idx = np.sort(rem_perm[:n_val])
        train_idx = np.sort(rem_perm[n_val:])
        if not _has_full_marginal_coverage(dataset.factors[train_idx], dataset.num_values):
            raise RuntimeError("Marginal coverage violated in hard_pairs train split.")
        return TierASplits(
            dataset=dataset,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=np.sort(test_idx),
            split_mode="hard_pairs",
            seed=seed,
        )

    raise ValueError(f"Unsupported Tier A split mode: {mode}")


def load_tier_b_splits(processed_dir: Path) -> TierBSplits:
    """Load cached CUB-200-2011 float16 embeddings and derived species-disjoint splits."""
    npz_path = processed_dir / "cub_resnet50_fp16.npz"
    meta_path = processed_dir / "cub_derived_factors.json"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Tier B processed files missing in {processed_dir}. Run `scripts/prepare_phase1_data.py` first."
        )

    bundle = np.load(npz_path, allow_pickle=False)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    embeddings = bundle["embeddings"].astype(np.float32)
    # L2-normalize visual embeddings for stable dot-product / MLP referential training
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-8)

    image_class_idx = bundle["image_class_idx"].astype(np.int64)
    num_classes = len(meta["class_names"])
    class_to_images: dict[int, np.ndarray] = {}
    for c in range(num_classes):
        class_to_images[c] = np.nonzero(image_class_idx == c)[0].astype(np.int64)

    return TierBSplits(
        embeddings=embeddings,
        image_ids=bundle["image_ids"].astype(np.int64),
        image_class_idx=image_class_idx,
        class_factors=bundle["class_factors"].astype(np.int64),
        class_names=list(meta["class_names"]),
        selected_groups=list(meta["selected_groups"]),
        group_value_names=[list(vals) for vals in meta["group_value_names"]],
        train_classes=bundle["train_classes"].astype(np.int64),
        val_classes=bundle["val_classes"].astype(np.int64),
        test_classes=bundle["test_classes"].astype(np.int64),
        class_to_images=class_to_images,
    )
