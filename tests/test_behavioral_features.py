"""Unit tests for Stage 6.1 strictly chronological behavioral features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.behavioral import (
    CausalBehaviorTracker,
    ChronologicalTargetEncoder,
    E1_FEATURES,
    E2_FEATURES,
    E3_FEATURES,
    E4_FEATURES,
    build_behavioral_features,
)
from src.models.ablation_6_1 import compute_recall_precision_targets


def _make_sample_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.DataFrame(
        {
            "TransactionID": [10, 20, 30, 40, 50],
            # Intentionally unsorted row order + tied timestamp at 200
            "TransactionDT": [300, 100, 200, 200, 400],
            "TransactionAmt": [100.0, 20.0, 40.0, 999.0, 60.0],
            "ProductCD": pd.Series(["W", "W", "C", "W", "W"], dtype="str"),
            "card1": [1001, 1001, 1001, 1001, 1001],
            "card2": [111.0, 111.0, 111.0, 111.0, 111.0],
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
            "TransactionID": [60, 70, 80],
            "TransactionDT": [500, 500, 5000],
            "TransactionAmt": [50.0, 200.0, 75.0],
            "ProductCD": pd.Series(["W", "H", "W"], dtype="str"),
            "card1": [1001, 9999, np.nan],  # seen, unseen, missing card1
            "card2": [111.0, 888.0, np.nan],
            "addr1": [315.0, np.nan, np.nan],
            "P_emaildomain": pd.Series(["gmail.com", "newmail.com", pd.NA], dtype="str"),
            "R_emaildomain": pd.Series([pd.NA, "outlook.com", pd.NA], dtype="str"),
            "isFraud": [1, 1, 0],
        }
    )
    return train_df, val_df


def test_simultaneous_timestamp_isolation_and_strict_earlier_behavior() -> None:
    train_df, val_df = _make_sample_splits()
    train_feat, val_feat = build_behavioral_features(train_df, val_df, tier="E4", smoothing=10.0)

    # Row order & index preserved despite unsorted train_df
    assert train_feat.index.equals(train_df.index)
    assert val_feat.index.equals(val_df.index)
    expected_cols = list(E1_FEATURES + E2_FEATURES + E3_FEATURES + E4_FEATURES)
    assert list(train_feat.columns) == expected_cols

    # Earliest timestamp row (index 1, TransactionDT=100) has zero prior history
    assert train_feat.loc[1, "card1_prior_tx_count"] == 0
    assert np.isnan(train_feat.loc[1, "card1_time_since_last_tx"])
    assert np.isnan(train_feat.loc[1, "card1_prior_amt_mean"])
    assert np.isnan(train_feat.loc[1, "card1_prior_fraud_rate"])

    # Simultaneous timestamps at TransactionDT=200 (indices 2 and 3)
    # Must BOTH see only index 1 (TransactionDT=100) and NOT each other!
    for idx in (2, 3):
        assert train_feat.loc[idx, "card1_prior_tx_count"] == 1
        assert train_feat.loc[idx, "card1_time_since_last_tx"] == 100.0
        assert np.isclose(train_feat.loc[idx, "card1_prior_amt_mean"], 20.0)
        assert np.isnan(train_feat.loc[idx, "card1_prior_amt_std"])
        # Only index 1 (isFraud=1) precedes t=200 => global=1.0, card1=(1+10*1)/(1+10)=1.0
        assert np.isclose(train_feat.loc[idx, "card1_prior_fraud_rate"], 1.0)

    # Index 0 (TransactionDT=300) sees indices 1, 2, 3 (3 prior txs: 20, 40, 999)
    assert train_feat.loc[0, "card1_prior_tx_count"] == 3
    assert train_feat.loc[0, "card1_prior_tx_1h"] == 3
    assert train_feat.loc[0, "card1_prior_unique_addr1"] == 2  # {315, 400}
    assert train_feat.loc[0, "card1_prior_unique_email"] == 2  # {gmail, yahoo}
    expected_mean = (20.0 + 40.0 + 999.0) / 3.0
    assert np.isclose(train_feat.loc[0, "card1_prior_amt_mean"], expected_mean, rtol=1e-5)


def test_no_future_and_no_current_or_val_label_leakage() -> None:
    train_df, val_df = _make_sample_splits()
    base_tr, base_va = build_behavioral_features(train_df, val_df, tier="E4")

    # 1. Future feature mutation must not leak backward into earlier timestamps
    mod_train_future = train_df.copy()
    mod_train_future.loc[4, "TransactionAmt"] = 50000.0
    mod_train_future.loc[4, "isFraud"] = 1
    mod_tr_future, _ = build_behavioral_features(mod_train_future, val_df, tier="E4")
    early_mask = train_df["TransactionDT"] < 400
    pd.testing.assert_frame_equal(base_tr.loc[early_mask], mod_tr_future.loc[early_mask])

    mod_val_future = val_df.copy()
    mod_val_future.loc[2, "TransactionAmt"] = 99999.0
    _, mod_va_future = build_behavioral_features(train_df, mod_val_future, tier="E4")
    pd.testing.assert_frame_equal(base_va.iloc[:2], mod_va_future.iloc[:2])

    # 2. Current-row label mutation must not alter that row's own features
    mod_train_label = train_df.copy()
    mod_train_label.loc[4, "isFraud"] = 1 - mod_train_label.loc[4, "isFraud"]
    mod_tr_label, _ = build_behavioral_features(mod_train_label, val_df, tier="E4")
    pd.testing.assert_series_equal(base_tr.loc[4], mod_tr_label.loc[4])

    # 3. Flipping all validation labels must NOT change ANY validation feature at all
    mod_val_label = val_df.copy()
    mod_val_label["isFraud"] = 1 - mod_val_label["isFraud"]
    _, mod_va_label = build_behavioral_features(train_df, mod_val_label, tier="E4")
    pd.testing.assert_frame_equal(base_va, mod_va_label)


def test_missing_unseen_groups_and_determinism() -> None:
    train_df, val_df = _make_sample_splits()
    tr1, va1 = build_behavioral_features(train_df, val_df, tier="E4")
    tr2, va2 = build_behavioral_features(train_df, val_df, tier="E4")
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(va1, va2)

    # Row 1 of val has unseen card1=9999, missing addr1, unseen P_emaildomain
    assert va1.loc[1, "card1_prior_tx_count"] == 0
    assert va1.loc[1, "card1_addr1_prior_tx_count"] == 0
    assert va1.loc[1, "is_new_card1_addr1"] == 0
    assert va1.loc[1, "is_new_card1_email"] == 0
    # Unseen card1 prior fraud rate falls back cleanly to train global rate (2/5 = 0.4)
    assert np.isclose(va1.loc[1, "card1_prior_fraud_rate"], 0.4)

    # Row 2 of val has missing card1=NaN
    assert va1.loc[2, "card1_prior_tx_count"] == 0
    assert np.isnan(va1.loc[2, "card1_prior_amt_mean"])


def test_compute_recall_precision_targets_and_errors() -> None:
    y_val = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.7, 0.5, 0.6, 0.8, 0.9, 0.95])
    summary = compute_recall_precision_targets(y_val, y_prob)
    assert summary["meets_80_recall_and_50_precision"] is True
    assert summary["precision_at_80_recall"] >= 0.50
    assert summary["recall_at_50_precision"] >= 0.80

    with pytest.raises(ValueError, match="Unsupported tier"):
        build_behavioral_features(pd.DataFrame(), pd.DataFrame(), tier="E9")

    encoder = ChronologicalTargetEncoder()
    with pytest.raises(RuntimeError, match="fitted"):
        encoder.transform(pd.DataFrame())
