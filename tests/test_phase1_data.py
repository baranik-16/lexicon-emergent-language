"""Unit tests for Phase 1: Tier A generator, Hamming distances, and CUB parser/factor derivation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lexicon.data import (
    build_cub_class_splits,
    format_manual_cub_guide,
    generate_tier_a,
    pairwise_hamming_distance,
    parse_and_derive_cub_factors,
    verify_cub_directory,
)


def test_tier_a_generation_determinism_and_shapes() -> None:
    ds1 = generate_tier_a(num_attributes=4, num_values=6, seed=77)
    ds2 = generate_tier_a(num_attributes=4, num_values=6, seed=77)

    assert ds1.num_objects == 6**4
    assert ds1.input_dim == 24
    np.testing.assert_array_equal(ds1.factors, ds2.factors)
    np.testing.assert_allclose(ds1.one_hot, ds2.one_hot)
    # Every object has exactly F active bits
    np.testing.assert_allclose(ds1.one_hot.sum(axis=1), np.full(ds1.num_objects, 4.0))

    card = ds1.describe_object(0)
    assert len(card["attributes"]) == 4
    assert isinstance(card["label"], str) and len(card["label"]) > 0


def test_pairwise_hamming_distance() -> None:
    factors = np.array(
        [
            [0, 1, 2, 3],
            [0, 1, 2, 4],
            [9, 8, 7, 6],
        ],
        dtype=np.int64,
    )
    dists = pairwise_hamming_distance(factors)
    expected = np.array(
        [
            [0, 1, 4],
            [1, 0, 4],
            [4, 4, 0],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(dists, expected)


def test_cub_class_splits_disjoint() -> None:
    splits = build_cub_class_splits(200, 140, 30, 30, seed=2026)
    train_set = set(splits["train"].tolist())
    val_set = set(splits["val"].tolist())
    test_set = set(splits["test"].tolist())

    assert len(train_set) == 140
    assert len(val_set) == 30
    assert len(test_set) == 30
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(range(200))


def test_cub_synthetic_directory_parser_and_manual_guide(tmp_path: Path) -> None:
    guide = format_manual_cub_guide(tmp_path)
    assert "data.caltech.edu/records/65de6-vp158" in guide
    assert "data ready" in guide

    # Verify missing directory returns valid=False cleanly
    status = verify_cub_directory(tmp_path / "CUB_200_2011")
    assert not status["valid"]

    # Build a miniature CUB-formatted mock directory to test robust parsing (including extra trailing tokens)
    cub_dir = tmp_path / "mock_cub"
    (cub_dir / "images" / "001.Mock_Bird").mkdir(parents=True)
    (cub_dir / "attributes").mkdir(parents=True)

    # Monkey-test _compute_image_level_group_consistency via miniature 200x312 fixture
    (cub_dir / "images" / "001.Mock_Bird" / "img1.jpg").write_bytes(b"jpg")
    images_lines = [f"{i + 1} 001.Mock_Bird/img1.jpg" for i in range(11788)]
    (cub_dir / "images.txt").write_text("\n".join(images_lines) + "\n", encoding="utf-8")
    classes_lines = [f"{c + 1} {c + 1:03d}.Species_{c + 1}" for c in range(200)]
    (cub_dir / "classes.txt").write_text("\n".join(classes_lines) + "\n", encoding="utf-8")
    labels_lines = [f"{i + 1} {(i % 200) + 1}" for i in range(11788)]
    (cub_dir / "image_class_labels.txt").write_text("\n".join(labels_lines) + "\n", encoding="utf-8")

    # 312 attributes across 12 groups of 5 values + 1 group of 252 values
    attr_lines: list[str] = []
    attr_id = 1
    for g in range(12):
        g_type = f"has_part_{g}_color" if g < 4 else f"has_morph_{g}"
        for v in range(5):
            attr_lines.append(f"{attr_id} {g_type}::val_{v}")
            attr_id += 1
    while attr_id <= 312:
        attr_lines.append(f"{attr_id} has_extra::val_{attr_id}")
        attr_id += 1
    (cub_dir / "attributes.txt").write_text("\n".join(attr_lines) + "\n", encoding="utf-8")

    rng = np.random.default_rng(123)
    mat = rng.uniform(0, 15, size=(200, 312)).astype(np.float32)
    for c in range(200):
        for g in range(12):
            mat[c, g * 5 + ((c + g) % 5)] = 90.0
    np.savetxt(cub_dir / "attributes" / "class_attribute_labels_continuous.txt", mat, fmt="%.2f")

    # Include a line with 6 tokens (simulating the real CUB timestamp extra-token quirk)
    (cub_dir / "attributes" / "image_attribute_labels.txt").write_text(
        "1 1 1 4 12.34 0.00\n2 2 1 3 8.10\n",
        encoding="utf-8",
    )

    meta = parse_and_derive_cub_factors(cub_dir, num_groups=7)
    assert len(meta.selected_groups) == 7
    assert meta.class_factors.shape == (200, 7)
    color_selected = [g for g in meta.selected_groups if g.endswith("_color")]
    assert len(color_selected) <= 2
