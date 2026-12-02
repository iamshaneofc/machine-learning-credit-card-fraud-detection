"""Unit tests for Stage 3 chronological splitting and leak-free preprocessing."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.data.split import chronological_train_val_test_split, summarize_splits
from src.features.preprocess import (
    build_preprocessor,
    count_matrix_nans,
    matrix_memory_mb,
    prepare_model_inputs,
    select_feature_columns,
)


def test_chronological_split_keeps_tied_timestamps_together_and_conserves_rows() -> None:
    # Unsorted input with tied timestamps around split boundaries
    df = pd.DataFrame(
        {
            "TransactionID": [10, 2, 1, 9, 5, 4, 3, 8, 7, 6],
            "TransactionDT": [500, 100, 100, 400, 200, 200, 200, 300, 300, 200],
            "isFraud": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        }
    )

    train_df, val_df, test_df = chronological_train_val_test_split(
        df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15
    )

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert train_df["TransactionDT"].max() < val_df["TransactionDT"].min()
    assert val_df["TransactionDT"].max() < test_df["TransactionDT"].min()

    # No timestamp appears in more than one split
    train_dts = set(train_df["TransactionDT"])
    val_dts = set(val_df["TransactionDT"])
    test_dts = set(test_df["TransactionDT"])
    assert train_dts.isdisjoint(val_dts)
    assert train_dts.isdisjoint(test_dts)
    assert val_dts.isdisjoint(test_dts)

    summary = summarize_splits(train_df, val_df, test_df)
    assert int(summary["rows"].sum()) == len(df)
    assert int(summary["fraud_count"].sum()) == int(df["isFraud"].sum())


def test_chronological_split_invalid_inputs() -> None:
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [10, 20, 30, 40],
            "isFraud": [0, 0, 1, 0],
        }
    )

    with pytest.raises(ValueError, match="strictly positive"):
        chronological_train_val_test_split(df, train_ratio=0.0, val_ratio=0.5, test_ratio=0.5)
    with pytest.raises(ValueError, match="sum to 1.0"):
        chronological_train_val_test_split(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.1)

    few_timestamps = pd.DataFrame(
        {"TransactionID": [1, 2, 3, 4], "TransactionDT": [10, 10, 20, 20]}
    )
    with pytest.raises(ValueError, match="distinct"):
        chronological_train_val_test_split(few_timestamps)


def test_select_feature_columns_uses_train_missingness_only() -> None:
    train_df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5],
            "TransactionDT": [100, 200, 300, 400, 500],
            "isFraud": [0, 0, 1, 0, 0],
            "num_keep": [1.0, np.nan, 3.0, 4.0, 5.0],
            "num_drop": [np.nan, np.nan, np.nan, np.nan, 1.0],  # 80% missing in train
            "cat_keep": pd.Series(["a", "b", pd.NA, "a", "b"], dtype="str"),
        }
    )

    schema = select_feature_columns(train_df, missing_threshold=0.75)
    assert schema["numeric_cols"] == ["num_keep"]
    assert schema["categorical_cols"] == ["cat_keep"]
    assert schema["dropped_high_missing_cols"] == ["num_drop"]
    assert set(schema["excluded_cols"]) == {"TransactionID", "TransactionDT", "isFraud"}


@pytest.mark.parametrize("model_type", ["linear", "tree"])
def test_preprocessor_handles_missing_unseen_and_determinism(
    model_type: str, tmp_path
) -> None:
    train_df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [10, 20, 30, 40],
            "isFraud": [0, 0, 1, 0],
            "amt": [10.0, 20.0, np.nan, 40.0],
            "prod": pd.Series(["W", "C", pd.NA, "W"], dtype="str"),
        }
    )
    val_df = pd.DataFrame(
        {
            "TransactionID": [5, 6],
            "TransactionDT": [50, 60],
            "isFraud": [0, 1],
            "amt": [np.nan, 1000.0],
            "prod": pd.Series(["NEW_CAT", pd.NA], dtype="str"),
        }
    )

    schema = select_feature_columns(train_df, missing_threshold=0.90)
    X_train_raw = prepare_model_inputs(train_df, schema["numeric_cols"], schema["categorical_cols"])
    X_val_raw = prepare_model_inputs(val_df, schema["numeric_cols"], schema["categorical_cols"])

    preprocessor = build_preprocessor(
        schema["numeric_cols"], schema["categorical_cols"], model_type=model_type
    )
    X_train = preprocessor.fit_transform(X_train_raw)
    train_medians_before = preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_.copy()
    X_val_1 = preprocessor.transform(X_val_raw)
    X_val_2 = preprocessor.transform(X_val_raw)
    train_medians_after = preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_

    # Transforming validation data must not alter fitted training statistics
    assert np.array_equal(train_medians_before, train_medians_after)
    assert train_medians_before[0] == 20.0  # median of [10, 20, 40]

    assert count_matrix_nans(X_train) == 0
    assert count_matrix_nans(X_val_1) == 0
    assert X_train.dtype == np.float32
    assert X_val_1.dtype == np.float32
    assert matrix_memory_mb(X_val_1) >= 0

    if model_type == "linear":
        assert sparse.issparse(X_train)
        assert sparse.issparse(X_val_1)
        assert np.array_equal(X_val_1.toarray(), X_val_2.toarray())
        # Unseen category in row 0 should produce all zeros in one-hot columns (cols 1..)
        assert X_val_1.toarray()[0, 1:].sum() == 0.0
    else:
        assert isinstance(X_train, np.ndarray)
        assert np.array_equal(X_val_1, X_val_2)
        # Unseen category in row 0 maps to unknown_value = -1.0
        assert X_val_1[0, 1] == -1.0

    # Verify joblib persistence round-trip
    saved_path = tmp_path / f"preprocessor_{model_type}.joblib"
    joblib.dump(preprocessor, saved_path)
    reloaded = joblib.load(saved_path)
    X_val_reloaded = reloaded.transform(X_val_raw)
    if model_type == "linear":
        assert np.array_equal(X_val_1.toarray(), X_val_reloaded.toarray())
    else:
        assert np.array_equal(X_val_1, X_val_reloaded)
