"""Project paths, dataset locations, and reproducibility constants."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DEFAULT_RAW_DATA_DIR: Path = Path(r"Z:\ML Fraud Detection\ieee-fraud-detection")
REPO_RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR: Path = PROJECT_ROOT / "data" / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
EVALUATION_DIR: Path = REPORTS_DIR / "evaluation"

DATASET_FILES: dict[str, str] = {
    "train_transaction": "train_transaction.csv",
    "train_identity": "train_identity.csv",
    "test_transaction": "test_transaction.csv",
    "test_identity": "test_identity.csv",
    "sample_submission": "sample_submission.csv",
}

RANDOM_SEED: int = 42


def get_data_dir() -> Path:
    """Resolve the directory containing the raw IEEE-CIS CSV files.

    Precedence:
    1. ``IEEE_FRAUD_DATA_DIR`` environment variable (if set).
    2. ``DEFAULT_RAW_DATA_DIR`` (existing local extracted dataset).
    3. ``REPO_RAW_DATA_DIR`` (``data/raw/`` fallback).
    """
    env_dir = os.environ.get("IEEE_FRAUD_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    if DEFAULT_RAW_DATA_DIR.exists():
        return DEFAULT_RAW_DATA_DIR
    return REPO_RAW_DATA_DIR
