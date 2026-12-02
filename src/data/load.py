"""Read-only dataset verification and independent CSV loading utilities."""

from __future__ import annotations

import csv
import ctypes
import gc
import os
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


def get_system_memory_mb() -> dict[str, float] | None:
    """Return total and available physical system RAM in MB, or None if unavailable."""
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            mb = 1024.0 ** 2
            return {
                "total_mb": round(status.ullTotalPhys / mb, 2),
                "available_mb": round(status.ullAvailPhys / mb, 2),
            }

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            mb = 1024.0 ** 2
            return {
                "total_mb": round((page_size * total_pages) / mb, 2),
                "available_mb": round((page_size * avail_pages) / mb, 2),
            }
        except (ValueError, OSError):
            return None
    return None


def estimate_merge_memory_mb(
    transaction_df: pd.DataFrame,
    identity_df: pd.DataFrame,
) -> dict[str, float]:
    """Estimate merged DataFrame size and worst-case peak RAM during merge."""
    tx_mb = float(transaction_df.memory_usage(deep=True).sum()) / (1024.0 ** 2)
    id_mb = float(identity_df.memory_usage(deep=True).sum()) / (1024.0 ** 2)
    # In pandas 3 Copy-on-Write, matching columns may share buffers, while worst-case
    # reindexing/copying briefly holds inputs alongside the merged output.
    estimated_merged_mb = tx_mb + id_mb * (len(transaction_df) / max(len(identity_df), 1)) * 0.35
    worst_case_peak_mb = tx_mb + id_mb + estimated_merged_mb
    return {
        "transaction_mb": round(tx_mb, 2),
        "identity_mb": round(id_mb, 2),
        "estimated_merged_mb": round(estimated_merged_mb, 2),
        "worst_case_peak_mb": round(worst_case_peak_mb, 2),
    }


def merge_transaction_identity(
    transaction_df: pd.DataFrame,
    identity_df: pd.DataFrame,
    key: str = "TransactionID",
    add_indicator: bool = True,
) -> pd.DataFrame:
    """Left-join identity attributes onto transactions with strict 1-to-1 validation."""
    if key not in transaction_df.columns:
        raise KeyError(f"Key '{key}' not found in transaction DataFrame.")
    if key not in identity_df.columns:
        raise KeyError(f"Key '{key}' not found in identity DataFrame.")

    merged = pd.merge(
        transaction_df,
        identity_df,
        on=key,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if add_indicator:
        if "has_identity" in merged.columns:
            raise ValueError("Column 'has_identity' already exists before merge.")
        has_identity = pd.Series(
            merged[key].isin(identity_df[key]).astype("int8"),
            index=merged.index,
            name="has_identity",
        )
        merged = pd.concat([merged, has_identity], axis=1)

    return merged


def validate_merged_data(
    merged_df: pd.DataFrame,
    transaction_df: pd.DataFrame,
    identity_df: pd.DataFrame,
    key: str = "TransactionID",
    has_indicator: bool = True,
) -> dict[str, Any]:
    """Verify merge row/column invariants, key uniqueness, and label preservation."""
    expected_rows = len(transaction_df)
    expected_cols = (
        len(transaction_df.columns)
        + len(identity_df.columns)
        - 1
        + (1 if has_indicator else 0)
    )

    if len(merged_df) != expected_rows:
        raise ValueError(f"Row count mismatch after merge: {len(merged_df)} != {expected_rows}")
    if merged_df.shape[1] != expected_cols:
        raise ValueError(
            f"Column count mismatch after merge: {merged_df.shape[1]} != {expected_cols}"
        )
    if not merged_df[key].is_unique:
        raise ValueError(f"Duplicate '{key}' values introduced by merge.")
    if not merged_df[key].equals(transaction_df[key]):
        raise ValueError(f"'{key}' ordering or values changed during merge.")

    for col in ("isFraud", "TransactionDT", "TransactionAmt"):
        if col in transaction_df.columns and not merged_df[col].equals(transaction_df[col]):
            raise ValueError(f"Original '{col}' values altered during merge.")

    coverage_pct = (
        float(merged_df["has_identity"].mean() * 100.0)
        if has_indicator and "has_identity" in merged_df.columns and expected_rows > 0
        else 0.0
    )
    merged_mb = float(merged_df.memory_usage(deep=True).sum()) / (1024.0 ** 2)

    return {
        "rows": int(merged_df.shape[0]),
        "columns": int(merged_df.shape[1]),
        "key_is_unique": bool(merged_df[key].is_unique),
        "transaction_values_preserved": True,
        "identity_coverage_pct": round(coverage_pct, 4),
        "merged_memory_mb": round(merged_mb, 2),
    }


def load_merged_train_data(
    data_dir: Path | str | None = None,
    validate: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and 1-to-1 left-join training tables, releasing intermediates afterward."""
    tx_df = load_train_transaction(data_dir=data_dir)
    id_df = load_train_identity(data_dir=data_dir)

    mem_info = get_system_memory_mb()
    mem_est = estimate_merge_memory_mb(tx_df, id_df)
    merged_df = merge_transaction_identity(tx_df, id_df, add_indicator=True)

    validation: dict[str, Any] = {}
    if validate:
        validation = validate_merged_data(merged_df, tx_df, id_df, has_indicator=True)

    validation["system_memory_mb"] = mem_info
    validation["memory_estimate_mb"] = mem_est

    del tx_df, id_df
    gc.collect()

    return merged_df, validation
