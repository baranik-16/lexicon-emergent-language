"""Unit tests for Phase 0 scaffold: seeding, paths, config loader, and logging."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lexicon.utils import (
    CONFIGS_DIR,
    PROJECT_ROOT,
    ensure_project_dirs,
    get_device,
    get_logger,
    load_config,
    log_jsonl,
    save_yaml,
    seed_everything,
)


def test_project_structure_exists() -> None:
    created = ensure_project_dirs()
    assert PROJECT_ROOT.exists()
    for directory in created:
        assert directory.exists() and directory.is_dir()
    assert (CONFIGS_DIR / "default.yaml").exists()


def test_seed_everything_determinism() -> None:
    rng_a = seed_everything(12345)
    arr_a = rng_a.normal(size=8)
    tensor_a = torch.randn(4, 4)

    rng_b = seed_everything(12345)
    arr_b = rng_b.normal(size=8)
    tensor_b = torch.randn(4, 4)

    np.testing.assert_allclose(arr_a, arr_b)
    assert torch.allclose(tensor_a, tensor_b)


def test_get_device_resolution() -> None:
    cpu_dev = get_device("cpu")
    assert cpu_dev.type == "cpu"
    auto_dev = get_device("auto")
    assert auto_dev.type in {"cpu", "cuda"}


def test_config_loading_and_overrides(tmp_path: Path) -> None:
    base_cfg = load_config(CONFIGS_DIR / "default.yaml")
    assert base_cfg["project"]["name"] == "lexicon"
    assert base_cfg["tier_a"]["num_attributes"] == 4

    overlay_file = tmp_path / "exp.yaml"
    save_yaml(overlay_file, {"referential_game": {"vocab_size": 32}})
    merged = load_config(
        overlay_file,
        base_path=CONFIGS_DIR / "default.yaml",
        overrides=["referential_game.max_len=6", "project.seed=99"],
    )
    assert merged["referential_game"]["vocab_size"] == 32
    assert merged["referential_game"]["max_len"] == 6
    assert merged["project"]["seed"] == 99

    with pytest.raises(ValueError):
        load_config(overlay_file, overrides=["malformed_override"])


def test_logging_and_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "run.log"
    jsonl_path = tmp_path / "metrics.jsonl"

    logger = get_logger("lexicon.test_phase0", log_file=log_path)
    logger.info("Phase 0 smoke check")
    log_jsonl(jsonl_path, {"step": 1, "acc": 0.875})

    assert log_path.exists()
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["step"] == 1
    assert parsed["acc"] == 0.875
    assert "timestamp_utc" in parsed
