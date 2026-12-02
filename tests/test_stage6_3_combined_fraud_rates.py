"""Unit tests for Stage 6.3 combined historical fraud-rate features (E7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.behavioral import (
    E5_KEY_SPECS,
    E6_KEY_SPECS,
    E7_KEY_SPECS,
    build_historical_fraud_rate_features,
)
from tests.test_stage6_2_fraud_rates import _sample_splits


def test_e7_spec_combines_e5_and_e6_without_e1_to_e3() -> None:
    assert len(E7_KEY_SPECS) == 9
    assert set(E7_KEY_SPECS.keys()) == set(E5_KEY_SPECS.keys()) | set(E6_KEY_SPECS.keys())


def test_e7_timestamp_isolation_leakage_alignment_and_determinism() -> None:
    train_df, val_df = _sample_splits()
    tr_e7, va_e7 = build_historical_fraud_rate_features(
        train_df, val_df, key_specs=E7_KEY_SPECS, smoothing=10.0
    )

    assert tr_e7.index.equals(train_df.index)
    assert va_e7.index.equals(val_df.index)
    assert list(tr_e7.columns) == list(E7_KEY_SPECS.keys())

    # Earliest timestamp row (index 1, DT=100) has no prior labels
    assert tr_e7.loc[1].isna().all()

    # Simultaneous timestamps at DT=200 (indices 2 and 3) see only DT=100 (isFraud=1)
    for idx in (2, 3):
        assert np.isclose(tr_e7.loc[idx, "card1_prior_fraud_rate"], 1.0)
        assert np.isclose(tr_e7.loc[idx, "card1_addr1_prior_fraud_rate"], 1.0)

    # Determinism
    tr_rep, va_rep = build_historical_fraud_rate_features(
        train_df, val_df, key_specs=E7_KEY_SPECS, smoothing=10.0
    )
    pd.testing.assert_frame_equal(tr_e7, tr_rep)
    pd.testing.assert_frame_equal(va_e7, va_rep)

    # Validation label isolation
    mod_val = val_df.copy()
    mod_val["isFraud"] = 1 - mod_val["isFraud"]
    _, va_mod = build_historical_fraud_rate_features(
        train_df, mod_val, key_specs=E7_KEY_SPECS, smoothing=10.0
    )
    pd.testing.assert_frame_equal(va_e7, va_mod)

    # Unseen/missing identifiers fall back cleanly with 0 NaNs in validation
    assert not va_e7.isna().any().any()
    for col in va_e7.columns:
        assert np.isclose(va_e7.loc[1, col], 0.4)
