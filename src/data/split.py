"""Tie-safe chronological train / validation / holdout-test splitting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def chronological_train_val_test_split(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    id_col: str | None = "TransactionID",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame chronologically without splitting tied timestamps.

    Partitions are chosen at unique ``time_col`` group boundaries closest to the
    target proportions so that ``train_max_dt < val_min_dt`` and
    ``val_max_dt < test_min_dt`` always hold.
    """
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("All split ratios must be strictly positive.")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.6f}."
        )
    if time_col not in df.columns:
        raise KeyError(f"Time column '{time_col}' not found in DataFrame.")
    if df[time_col].isna().any():
        raise ValueError(f"Time column '{time_col}' contains null values.")
    if len(df) < 3:
        raise ValueError("Need at least 3 rows to form train, validation, and test splits.")

    sort_cols = [time_col]
    if id_col is not None and id_col in df.columns:
        sort_cols.append(id_col)

    # Avoid copying a multi-GB DataFrame if already sorted by (time_col, id_col)
    already_sorted = bool(df[time_col].is_monotonic_increasing)
    if already_sorted and len(sort_cols) == 2:
        tied_mask = df[time_col].duplicated(keep=False)
        if tied_mask.any():
            tied_df = df.loc[tied_mask, sort_cols]
            # Verify each tied time group has monotonic id_col
            id_diffs = tied_df.groupby(time_col, sort=False)[id_col].diff()
            already_sorted = bool((id_diffs.dropna() >= 0).all())

    ordered = df if already_sorted else df.sort_values(sort_cols, kind="mergesort")

    times = ordered[time_col].to_numpy()
    unique_times, first_indices = np.unique(times, return_index=True)
    if len(unique_times) < 3:
        raise ValueError(
            f"Need at least 3 distinct '{time_col}' values to avoid splitting tied timestamps."
        )

    n_rows = len(ordered)
    candidate_cuts = first_indices[1:]  # Valid group boundaries strictly inside (0, n_rows)

    target_cut1 = n_rows * train_ratio
    idx1 = int(np.argmin(np.abs(candidate_cuts[:-1] - target_cut1)))
    cut1 = int(candidate_cuts[idx1])

    later_cuts = candidate_cuts[idx1 + 1 :]
    target_cut2 = n_rows * (train_ratio + val_ratio)
    idx2 = int(np.argmin(np.abs(later_cuts - target_cut2)))
    cut2 = int(later_cuts[idx2])

    train_df = ordered.iloc[:cut1]
    val_df = ordered.iloc[cut1:cut2]
    test_df = ordered.iloc[cut2:]

    validate_chronological_splits(
        train_df, val_df, test_df, expected_total_rows=n_rows, time_col=time_col
    )
    return train_df, val_df, test_df


def validate_chronological_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    expected_total_rows: int | None = None,
    time_col: str = "TransactionDT",
) -> None:
    """Assert non-empty partitions, row conservation, and strict time separation."""
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        if len(part) == 0:
            raise ValueError(f"Split '{name}' is empty.")
        if time_col not in part.columns:
            raise KeyError(f"Time column '{time_col}' missing from split '{name}'.")

    total_rows = len(train_df) + len(val_df) + len(test_df)
    if expected_total_rows is not None and total_rows != expected_total_rows:
        raise ValueError(f"Row conservation failed: {total_rows} != {expected_total_rows}")

    train_max = train_df[time_col].max()
    val_min = val_df[time_col].min()
    val_max = val_df[time_col].max()
    test_min = test_df[time_col].min()

    if not (train_max < val_min):
        raise ValueError(
            f"Chronological boundary violation between train and val: {train_max} >= {val_min}"
        )
    if not (val_max < test_min):
        raise ValueError(
            f"Chronological boundary violation between val and test: {val_max} >= {test_min}"
        )


def summarize_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    time_col: str = "TransactionDT",
    target_col: str = "isFraud",
) -> pd.DataFrame:
    """Return row counts, proportions, fraud statistics, and timestamp bounds per split."""
    total_rows = len(train_df) + len(val_df) + len(test_df)
    rows: list[dict[str, Any]] = []
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        row_count = int(len(part))
        fraud_count = int(part[target_col].sum()) if target_col in part.columns else 0
        fraud_rate_pct = round((fraud_count / row_count * 100.0), 4) if row_count else 0.0
        rows.append(
            {
                "split": name,
                "rows": row_count,
                "share_pct": round((row_count / total_rows * 100.0), 4) if total_rows else 0.0,
                "fraud_count": fraud_count,
                "fraud_rate_pct": fraud_rate_pct,
                "min_dt": int(part[time_col].min()),
                "max_dt": int(part[time_col].max()),
            }
        )
    return pd.DataFrame(rows).set_index("split")
