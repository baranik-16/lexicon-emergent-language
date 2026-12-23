"""Core utilities for reproducibility, configuration, paths, and structured logging."""

from lexicon.utils.config import deep_merge, load_config, save_yaml
from lexicon.utils.logging import get_logger, log_jsonl
from lexicon.utils.paths import (
    ARTIFACTS_DIR,
    CONFIGS_DIR,
    DATA_DIR,
    DOCS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
    ensure_project_dirs,
)
from lexicon.utils.seed import get_device, seed_everything

__all__ = [
    "ARTIFACTS_DIR",
    "CONFIGS_DIR",
    "DATA_DIR",
    "DOCS_DIR",
    "PROCESSED_DATA_DIR",
    "PROJECT_ROOT",
    "RAW_DATA_DIR",
    "REPORTS_DIR",
    "RESULTS_DIR",
    "deep_merge",
    "ensure_project_dirs",
    "get_device",
    "get_logger",
    "load_config",
    "log_jsonl",
    "save_yaml",
    "seed_everything",
]
