"""Simple, reusable aggregation helpers for exploratory data analysis."""

from __future__ import annotations

import pandas as pd


def summarize_group_fraud_rate(
    df: pd.DataFrame,
    group_col: str,
    target_col: str = "isFraud",
    min_count: int = 100,
    top_n: int | None = 15,
    sort_by: str = "tx_count",
    dropna: bool = False,
) -> pd.DataFrame:
    """Summarize transaction counts and fraud rates by category.

    Always returns transaction counts alongside fraud counts and fraud rates,
    filtering out groups smaller than ``min_count`` to avoid noisy rates.
    """
    if group_col not in df.columns:
        raise KeyError(f"Column '{group_col}' not found in DataFrame.")
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")
    if min_count < 1:
        raise ValueError("min_count must be at least 1.")
    if sort_by not in {"tx_count", "fraud_rate_pct", "fraud_count"}:
        raise ValueError(f"Unsupported sort_by value: {sort_by}")

    total_rows = len(df)
    series_group = df[group_col]
    if not dropna and series_group.isna().any():
        series_group = series_group.astype("object").fillna("<MISSING>")

    # Slice only the two needed columns to avoid copying wide DataFrames
    work = pd.DataFrame({"_group_key": series_group, target_col: df[target_col]})
    grouped = work.groupby("_group_key", observed=True)[target_col].agg(
        tx_count="count", fraud_count="sum", fraud_rate="mean"
    )
    grouped.index.name = group_col
    grouped = grouped[grouped["tx_count"] >= min_count].copy()
    grouped["tx_share_pct"] = (
        (grouped["tx_count"] / total_rows * 100.0).round(4) if total_rows else 0.0
    )
    grouped["fraud_rate_pct"] = (grouped["fraud_rate"] * 100.0).round(4)
    grouped = grouped[["tx_count", "tx_share_pct", "fraud_count", "fraud_rate_pct"]]
    grouped["tx_count"] = grouped["tx_count"].astype(int)
    grouped["fraud_count"] = grouped["fraud_count"].astype(int)

    grouped = grouped.sort_values(by=[sort_by, "tx_count"], ascending=[False, False])
    if top_n is not None:
        grouped = grouped.head(top_n)
    return grouped


def summarize_missingness_by_target(
    df: pd.DataFrame,
    target_col: str = "isFraud",
    exclude_cols: tuple[str, ...] = ("TransactionID", "isFraud"),
) -> pd.DataFrame:
    """Compare column-level missing percentages across legitimate and fraud rows."""
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    feature_cols = [c for c in df.columns if c not in exclude_cols]
    legit_mask = df[target_col] == 0
    fraud_mask = df[target_col] == 1
    has_legit = bool(legit_mask.any())
    has_fraud = bool(fraud_mask.any())

    rows: list[dict[str, float | str]] = []
    for col in feature_cols:
        is_na = df[col].isna()
        overall = float(is_na.mean() * 100.0) if len(df) else 0.0
        legit = float(is_na[legit_mask].mean() * 100.0) if has_legit else 0.0
        fraud = float(is_na[fraud_mask].mean() * 100.0) if has_fraud else 0.0
        rows.append(
            {
                "column": col,
                "overall_missing_pct": round(overall, 4),
                "legit_missing_pct": round(legit, 4),
                "fraud_missing_pct": round(fraud, 4),
                "abs_diff_pct": round(abs(fraud - legit), 4),
            }
        )

    result = pd.DataFrame(rows).set_index("column")
    return result.sort_values(by=["abs_diff_pct", "overall_missing_pct"], ascending=[False, False])
