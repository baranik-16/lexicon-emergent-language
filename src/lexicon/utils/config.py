"""YAML configuration loading, deep merging, and dot-notation CLI overrides."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two configuration dictionaries without mutating inputs."""
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def apply_dot_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply 'section.key=value' overrides parsed via YAML scalar rules."""
    if not overrides:
        return deepcopy(config)
    result = deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'; expected 'section.key=value'")
        dotted_key, raw_value = item.split("=", 1)
        parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Empty key in override '{item}'")
        parsed_value = yaml.safe_load(raw_value)
        cursor = result
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = parsed_value
    return result


def load_config(
    path: Path | str,
    base_path: Path | str | None = None,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration file, optionally merging onto a base YAML and applying overrides."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Top-level YAML in {cfg_path} must be a mapping")

    if base_path is not None:
        base_cfg = load_config(base_path)
        loaded = deep_merge(base_cfg, loaded)

    return apply_dot_overrides(loaded, overrides)


def save_yaml(path: Path | str, data: dict[str, Any]) -> None:
    """Persist a dictionary cleanly to YAML."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)
