"""Unit tests for Stage 4 deterministic feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import (
    ENGINEERED_FEATURE_NAMES,
    engineer_features,
    get_engineered_feature_names,
)
from src.features.preprocess import select_feature_columns


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionID": [101, 102, 103],
            "isFraud": [0, 1, 0],
            "TransactionDT": [86400, 86400 + 21600, 86400 + 43200],  # day 1: 0h, 6h, 12h
            "TransactionAmt": [0.0, 99.0, np.nan],
            "ProductCD": pd.Series(["W", "C", "H"], dtype="str"),
            "R_emaildomain": pd.Series([pd.NA, "gmail.com", pd.NA], dtype="str"),
            "P_emaildomain": pd.Series(["yahoo.com", pd.NA, "gmail.com"], dtype="str"),
            "DeviceType": pd.Series([pd.NA, "mobile", "desktop"], dtype="str"),
            "dist1": [12.0, np.nan, 5.0],
            "addr1": [315.0, np.nan, 204.0],
        }
    )


def test_engineer_features_values_and_types() -> None:
    df = _sample_df()
    original_cols = list(df.columns)

    out = engineer_features(df)

    # Original DataFrame is not mutated
    assert list(df.columns) == original_cols
    assert len(out) == len(df)
    assert out["TransactionID"].equals(df["TransactionID"])
    assert out["isFraud"].equals(df["isFraud"])
    assert out["TransactionAmt"].equals(df["TransactionAmt"])
    assert list(out.columns) == original_cols + list(ENGINEERED_FEATURE_NAMES)

    # Time features: day 1 at 0h, 6h, 12h
    assert list(out["rel_day"]) == [1, 1, 1]
    assert np.allclose(out["rel_hour"], [0.0, 6.0, 12.0], atol=1e-6)
    assert np.allclose(out["rel_hour_sin"], [0.0, 1.0, 0.0], atol=1e-6)
    assert np.allclose(out["rel_hour_cos"], [1.0, 0.0, -1.0], atol=1e-6)

    # Log1p amount preserves NaN safely without raising
    assert np.isclose(out.loc[0, "TransactionAmt_log1p"], 0.0, atol=1e-6)
    assert np.isclose(out.loc[1, "TransactionAmt_log1p"], np.log1p(99.0), atol=1e-6)
    assert np.isnan(out.loc[2, "TransactionAmt_log1p"])

    # Missingness indicators
    assert list(out["is_missing_R_emaildomain"]) == [1, 0, 1]
    assert list(out["is_missing_P_emaildomain"]) == [0, 1, 0]
    assert list(out["is_missing_DeviceType"]) == [1, 0, 0]
    assert list(out["is_missing_dist1"]) == [0, 1, 0]
    assert list(out["is_missing_addr1"]) == [0, 1, 0]


def test_engineer_features_determinism_and_inference_without_target() -> None:
    df = _sample_df()
    out_1 = engineer_features(df)
    out_2 = engineer_features(df)
    pd.testing.assert_frame_equal(out_1, out_2)

    # Inference payload without isFraud must work identically on feature columns
    inference_df = df.drop(columns=["isFraud"])
    inf_out = engineer_features(inference_df)
    for col in get_engineered_feature_names():
        pd.testing.assert_series_equal(inf_out[col], out_1[col])


def test_engineer_features_integrates_with_stage3_column_selection() -> None:
    df = _sample_df()
    before_schema = select_feature_columns(df, missing_threshold=0.90)
    feat_df = engineer_features(df)
    after_schema = select_feature_columns(feat_df, missing_threshold=0.90)

    before_count = len(before_schema["numeric_cols"]) + len(before_schema["categorical_cols"])
    after_count = len(after_schema["numeric_cols"]) + len(after_schema["categorical_cols"])
    assert after_count - before_count == len(ENGINEERED_FEATURE_NAMES)
    assert "TransactionID" not in after_schema["numeric_cols"]
    assert "TransactionDT" not in after_schema["numeric_cols"]
    assert "isFraud" not in after_schema["numeric_cols"]


def test_engineer_features_validation_errors() -> None:
    df = _sample_df()

    with pytest.raises(KeyError, match="Missing required columns"):
        engineer_features(df.drop(columns=["TransactionDT"]))

    bad_dt = df.copy()
    bad_dt.loc[0, "TransactionDT"] = np.nan
    with pytest.raises(ValueError, match="TransactionDT"):
        engineer_features(bad_dt)

    bad_amt = df.copy()
    bad_amt.loc[0, "TransactionAmt"] = -5.0
    with pytest.raises(ValueError, match="negative"):
        engineer_features(bad_amt)

    already = engineer_features(df)
    with pytest.raises(ValueError, match="already exist"):
        engineer_features(already)
