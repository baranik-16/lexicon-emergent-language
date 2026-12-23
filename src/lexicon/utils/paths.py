"""Canonical repository paths and directory helpers."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
SCREENSHOTS_DIR: Path = DOCS_DIR / "screenshots"


def ensure_project_dirs() -> list[Path]:
    """Ensure all canonical project directories exist and return them."""
    dirs = [
        CONFIGS_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        ARTIFACTS_DIR,
        RESULTS_DIR,
        REPORTS_DIR,
        DOCS_DIR,
        SCREENSHOTS_DIR,
    ]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
    return dirs
