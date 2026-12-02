"""Unit tests for Stage 6.2 isolated single and composite historical fraud-rate features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.behavioral import (
    E5_KEY_SPECS,
    E6_KEY_SPECS,
    build_historical_fraud_rate_features,
)


def _sample_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5],
            # Unsorted order with tied timestamps at TransactionDT=200
            "TransactionDT": [300, 100, 200, 200, 400],
            "card1": [1001, 1001, 1001, 1001, 1001],
            "card2": [111.0, 111.0, 111.0, 111.0, 111.0],
            "ProductCD": pd.Series(["W", "W", "C", "W", "W"], dtype="str"),
            "addr1": [315.0, 315.0, 400.0, 315.0, 315.0],
            "P_emaildomain": pd.Series(
                ["gmail.com", "gmail.com", "yahoo.com", "gmail.com", "gmail.com"],
                dtype="str",
            ),
            "R_emaildomain": pd.Series(
                [pd.NA, pd.NA, "gmail.com", pd.NA, pd.NA],
                dtype="str",
            ),
            "isFraud": [0, 1, 1, 0, 0],
        }
    )
    val_df = pd.DataFrame(
        {
            "TransactionID": [6, 7, 8],
            "TransactionDT": [500, 600, 700],
            "card1": [1001, 9999, 1001],
            "card2": [111.0, 888.0, np.nan],
            "ProductCD": pd.Series(["W", "H", "C"], dtype="str"),
            "addr1": [315.0, np.nan, np.nan],
            "P_emaildomain": pd.Series(["gmail.com", "new.com", pd.NA], dtype="str"),
            "R_emaildomain": pd.Series([pd.NA, "outlook.com", pd.NA], dtype="str"),
            "isFraud": [1, 1, 0],
        }
    )
    return train_df, val_df


def test_e6_composite_timestamp_isolation_and_row_alignment() -> None:
    train_df, val_df = _sample_splits()
    tr_e6, va_e6 = build_historical_fraud_rate_features(
        train_df, val_df, key_specs=E6_KEY_SPECS, smoothing=10.0
    )

    assert tr_e6.index.equals(train_df.index)
    assert va_e6.index.equals(val_df.index)
    assert list(tr_e6.columns) == list(E6_KEY_SPECS.keys())

    # Earliest row (index 1, DT=100) has no prior labels -> NaN
    assert tr_e6.loc[1].isna().all()

    # Tied timestamp DT=200 (indices 2 and 3) see only index 1 (isFraud=1)
    for idx in (2, 3):
        assert np.isclose(tr_e6.loc[idx, "card1_addr1_prior_fraud_rate"], 1.0)
        assert np.isclose(tr_e6.loc[idx, "card1_addr1_P_emaildomain_prior_fraud_rate"], 1.0)

    # Index 0 (DT=300) sees (1001, 315) at DT=100 (1) and DT=200 idx3 (0): c=2, f=1
    # Prior global at DT<300: 3 rows (1, 1, 0) => 2/3
    expected_global = 2.0 / 3.0
    expected_pair = (1.0 + 10.0 * expected_global) / (2.0 + 10.0)
    assert np.isclose(tr_e6.loc[0, "card1_addr1_prior_fraud_rate"], expected_pair, rtol=1e-5)


@pytest.mark.parametrize("specs", [E5_KEY_SPECS, E6_KEY_SPECS])
def test_e5_e6_no_target_leakage_unseen_missing_and_determinism(specs: dict) -> None:
    train_df, val_df = _sample_splits()
    base_tr, base_va = build_historical_fraud_rate_features(
        train_df, val_df, key_specs=specs, smoothing=10.0
    )

    # Repeated run determinism
    rep_tr, rep_va = build_historical_fraud_rate_features(
        train_df, val_df, key_specs=specs, smoothing=10.0
    )
    pd.testing.assert_frame_equal(base_tr, rep_tr)
    pd.testing.assert_frame_equal(base_va, rep_va)

    # Flipping all validation labels must not alter any validation features
    mod_val = val_df.copy()
    mod_val["isFraud"] = 1 - mod_val["isFraud"]
    _, mod_va = build_historical_fraud_rate_features(
        train_df, mod_val, key_specs=specs, smoothing=10.0
    )
    pd.testing.assert_frame_equal(base_va, mod_va)

    # Flipping row 4's label (DT=400) must not alter rows <400 or row 4's own encoding
    mod_train = train_df.copy()
    mod_train.loc[4, "isFraud"] = 1 - mod_train.loc[4, "isFraud"]
    mod_tr, _ = build_historical_fraud_rate_features(
        mod_train, val_df, key_specs=specs, smoothing=10.0
    )
    pd.testing.assert_frame_equal(base_tr, mod_tr)

    # Unseen group in val row 1 (card1=9999, addr1=NaN, P_emaildomain='new.com')
    # must fall back cleanly to training global rate (2/5 = 0.4) with no NaNs
    assert not base_va.isna().any().any()
    for col in base_va.columns:
        assert np.isclose(base_va.loc[1, col], 0.4)


def test_build_historical_fraud_rate_features_chronology_guard() -> None:
    train_df, val_df = _sample_splits()
    bad_val = val_df.copy()
    bad_val.loc[0, "TransactionDT"] = 400  # ties train max DT
    with pytest.raises(ValueError, match="Chronological order violation"):
        build_historical_fraud_rate_features(train_df, bad_val, key_specs=E5_KEY_SPECS)
