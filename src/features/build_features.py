"""Deterministic, leak-free feature engineering for transaction records."""

from __future__ import annotations

import numpy as np
import pandas as pd

SECONDS_PER_DAY: int = 86400

# Selected from Stage 2 EDA where missingness differs across channels/classes
# without duplicating every sparse column.
DEFAULT_MISSING_INDICATOR_COLS: tuple[str, ...] = (
    "R_emaildomain",
    "P_emaildomain",
    "DeviceType",
    "dist1",
    "addr1",
)

ENGINEERED_FEATURE_NAMES: tuple[str, ...] = (
    "rel_day",
    "rel_hour",
    "rel_hour_sin",
    "rel_hour_cos",
    "TransactionAmt_log1p",
    "is_missing_R_emaildomain",
    "is_missing_P_emaildomain",
    "is_missing_DeviceType",
    "is_missing_dist1",
    "is_missing_addr1",
)


def engineer_features(
    df: pd.DataFrame,
    missing_indicator_cols: tuple[str, ...] = DEFAULT_MISSING_INDICATOR_COLS,
) -> pd.DataFrame:
    """Create row-wise time, amount, and missingness features without leakage.

    All transformations depend strictly on the current row and never read
    ``isFraud`` or future transactions. ``TransactionID``, ``TransactionDT``,
    ``TransactionAmt``, and ``isFraud`` (if present) are preserved unchanged.
    """
    required_cols = ("TransactionDT", "TransactionAmt", *missing_indicator_cols)
    missing_required = [col for col in required_cols if col not in df.columns]
    if missing_required:
        raise KeyError(f"Missing required columns for feature engineering: {missing_required}")

    if df["TransactionDT"].isna().any():
        raise ValueError("TransactionDT contains null values.")

    amt = df["TransactionAmt"].astype("float64")
    if (amt.dropna() < 0).any():
        raise ValueError("TransactionAmt contains negative values.")

    dt = df["TransactionDT"].to_numpy(dtype=np.int64)
    seconds_in_day = np.mod(dt, SECONDS_PER_DAY)
    angle = 2.0 * np.pi * (seconds_in_day / float(SECONDS_PER_DAY))

    new_cols: dict[str, np.ndarray] = {
        "rel_day": (dt // SECONDS_PER_DAY).astype(np.int32),
        "rel_hour": (seconds_in_day / 3600.0).astype(np.float32),
        "rel_hour_sin": np.sin(angle).astype(np.float32),
        "rel_hour_cos": np.cos(angle).astype(np.float32),
        "TransactionAmt_log1p": np.log1p(amt.to_numpy()).astype(np.float32),
    }

    for col in missing_indicator_cols:
        new_cols[f"is_missing_{col}"] = df[col].isna().to_numpy(dtype=np.int8)

    overlap = [col for col in new_cols if col in df.columns]
    if overlap:
        raise ValueError(f"Engineered columns already exist in DataFrame: {overlap}")

    engineered_df = pd.DataFrame(new_cols, index=df.index)
    return pd.concat([df, engineered_df], axis=1)


def get_engineered_feature_names(
    missing_indicator_cols: tuple[str, ...] = DEFAULT_MISSING_INDICATOR_COLS,
) -> list[str]:
    """Return the ordered list of engineered feature column names."""
    base = ["rel_day", "rel_hour", "rel_hour_sin", "rel_hour_cos", "TransactionAmt_log1p"]
    indicators = [f"is_missing_{col}" for col in missing_indicator_cols]
    return base + indicators
