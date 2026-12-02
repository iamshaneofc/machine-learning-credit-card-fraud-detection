"""Unit tests for Stage 2 EDA aggregation helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.eda import summarize_group_fraud_rate, summarize_missingness_by_target


def test_summarize_group_fraud_rate_filters_and_keeps_missing() -> None:
    df = pd.DataFrame(
        {
            "ProductCD": ["W", "W", "W", "C", "C", "H", None, None],
            "isFraud": [0, 0, 1, 1, 1, 0, 0, 1],
        }
    )

    summary = summarize_group_fraud_rate(df, "ProductCD", min_count=2, top_n=None)
    assert list(summary.columns) == ["tx_count", "tx_share_pct", "fraud_count", "fraud_rate_pct"]
    # "H" has count 1 < min_count=2 so it must be excluded
    assert "H" not in summary.index
    assert summary.loc["W", "tx_count"] == 3
    assert summary.loc["W", "fraud_count"] == 1
    assert summary.loc["C", "fraud_rate_pct"] == 100.0
    assert summary.loc["<MISSING>", "tx_count"] == 2
    assert summary.loc["<MISSING>", "fraud_rate_pct"] == 50.0


def test_summarize_group_fraud_rate_errors() -> None:
    df = pd.DataFrame({"ProductCD": ["W"], "isFraud": [0]})
    with pytest.raises(KeyError):
        summarize_group_fraud_rate(df, "MissingCol")
    with pytest.raises(ValueError):
        summarize_group_fraud_rate(df, "ProductCD", min_count=0)
    with pytest.raises(ValueError):
        summarize_group_fraud_rate(df, "ProductCD", sort_by="invalid")


def test_summarize_missingness_by_target() -> None:
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "isFraud": [0, 0, 1, 1],
            "feat_a": [1.0, 2.0, None, None],
            "feat_b": [1.0, None, 3.0, None],
        }
    )

    summary = summarize_missingness_by_target(df)
    assert list(summary.index) == ["feat_a", "feat_b"]
    assert summary.loc["feat_a", "legit_missing_pct"] == 0.0
    assert summary.loc["feat_a", "fraud_missing_pct"] == 100.0
    assert summary.loc["feat_a", "abs_diff_pct"] == 100.0
    assert summary.loc["feat_b", "abs_diff_pct"] == 0.0
