"""Read-only dataset verification and independent CSV loading utilities."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import DATASET_FILES, get_data_dir

REQUIRED_DATASET_FILES: tuple[str, ...] = (
    DATASET_FILES["train_transaction"],
    DATASET_FILES["train_identity"],
    DATASET_FILES["test_transaction"],
    DATASET_FILES["test_identity"],
    DATASET_FILES["sample_submission"],
)


def _resolve_dir(data_dir: Path | str | None) -> Path:
    return Path(data_dir) if data_dir is not None else get_data_dir()


def verify_dataset_files(
    data_dir: Path | str | None = None,
    required_files: tuple[str, ...] = REQUIRED_DATASET_FILES,
) -> dict[str, int]:
    """Verify that required dataset CSV files exist and are non-empty.

    Returns a mapping of filename to file size in bytes.
    """
    resolved_dir = _resolve_dir(data_dir)
    if not resolved_dir.exists() or not resolved_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {resolved_dir}")

    sizes: dict[str, int] = {}
    for filename in required_files:
        file_path = resolved_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {file_path}")
        size_bytes = file_path.stat().st_size
        if size_bytes <= 0:
            raise ValueError(f"Dataset file is empty (0 bytes): {file_path}")
        sizes[filename] = size_bytes
    return sizes


def read_csv_header(file_path: Path | str) -> list[str]:
    """Read only the header row of a CSV file without loading any records."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV file has no header row: {path}") from exc
    return header


def _load_csv(
    filename: str,
    data_dir: Path | str | None = None,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    resolved_dir = _resolve_dir(data_dir)
    verify_dataset_files(resolved_dir, required_files=(filename,))
    file_path = resolved_dir / filename
    return pd.read_csv(file_path, usecols=usecols, low_memory=False)


def load_train_transaction(
    data_dir: Path | str | None = None,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """Load ``train_transaction.csv`` with original pandas-inferred data types."""
    return _load_csv(
        DATASET_FILES["train_transaction"],
        data_dir=data_dir,
        usecols=usecols,
    )


def load_train_identity(
    data_dir: Path | str | None = None,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """Load ``train_identity.csv`` with original pandas-inferred data types."""
    return _load_csv(
        DATASET_FILES["train_identity"],
        data_dir=data_dir,
        usecols=usecols,
    )


def inspect_join_coverage(
    transaction_df: pd.DataFrame,
    identity_df: pd.DataFrame,
    key: str = "TransactionID",
) -> dict[str, Any]:
    """Inspect key uniqueness and join coverage without merging the tables."""
    if key not in transaction_df.columns:
        raise KeyError(f"Key '{key}' not found in transaction DataFrame.")
    if key not in identity_df.columns:
        raise KeyError(f"Key '{key}' not found in identity DataFrame.")

    tx_keys = transaction_df[key]
    id_keys = identity_df[key]

    tx_null_keys = int(tx_keys.isna().sum())
    id_null_keys = int(id_keys.isna().sum())

    tx_unique_idx = pd.Index(tx_keys.dropna()).unique()
    id_unique_idx = pd.Index(id_keys.dropna()).unique()
    matched_keys = tx_unique_idx.intersection(id_unique_idx)

    tx_unique_count = int(len(tx_unique_idx))
    id_unique_count = int(len(id_unique_idx))
    matched_count = int(len(matched_keys))
    coverage_pct = (matched_count / tx_unique_count * 100.0) if tx_unique_count else 0.0

    return {
        "key": key,
        "transaction_rows": int(len(transaction_df)),
        "transaction_null_keys": tx_null_keys,
        "transaction_unique_keys": tx_unique_count,
        "transaction_key_is_unique": bool(tx_keys.is_unique and tx_null_keys == 0),
        "transaction_key_dtype": str(tx_keys.dtype),
        "identity_rows": int(len(identity_df)),
        "identity_null_keys": id_null_keys,
        "identity_unique_keys": id_unique_count,
        "identity_key_is_unique": bool(id_keys.is_unique and id_null_keys == 0),
        "identity_key_dtype": str(id_keys.dtype),
        "matched_keys": matched_count,
        "transaction_coverage_pct": round(coverage_pct, 4),
        "transaction_only_keys": int(len(tx_unique_idx.difference(id_unique_idx))),
        "identity_only_keys": int(len(id_unique_idx.difference(tx_unique_idx))),
    }


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing counts, percentages, and dtypes."""
    total_rows = len(df)
    missing_count = df.isna().sum()
    missing_pct = (missing_count / total_rows * 100.0) if total_rows else 0.0
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": missing_count.astype(int),
            "missing_pct": missing_pct.round(4) if total_rows else 0.0,
            "non_null_count": (total_rows - missing_count).astype(int),
        }
    )
    summary.index.name = "column"
    return summary.sort_values(by=["missing_count", "column"], ascending=[False, True])
