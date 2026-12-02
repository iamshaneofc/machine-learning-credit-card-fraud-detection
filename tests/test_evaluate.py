"""Unit tests for Stage 6 threshold optimization, TreeSHAP interpretability, and bundle scoring."""

from __future__ import annotations

import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import engineer_features
from src.features.preprocess import build_preprocessor, prepare_model_inputs, select_feature_columns
from src.models.evaluate import (
    compute_treeshap_and_gain_importance,
    score_bundle_on_split,
    select_validation_operating_points,
)


def test_select_validation_operating_points_picks_max_f1_and_reports_alert_rate() -> None:
    y_val = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.15, 0.25, 0.35, 0.65, 0.55, 0.80, 0.90])

    result = select_validation_operating_points(
        y_val, y_prob, high_precision_floor=0.80, high_recall_floor=0.90
    )
    selected = result["selected_operating_point"]
    ops = result["operating_points"]

    assert selected["name"] == "max_f1"
    # At threshold=0.55: preds >= 0.55 -> [0,0,0,0,1,1,1,1] => TP=3, FP=1, FN=0 => P=0.75, R=1.0, F1=0.857143
    # At threshold=0.80: preds >= 0.80 -> [0,0,0,0,0,0,1,1] => TP=2, FP=0, FN=1 => P=1.0, R=0.6667, F1=0.80
    assert np.isclose(selected["threshold"], 0.55)
    assert np.isclose(selected["f1"], 0.857143, atol=1e-5)
    assert selected["alert_rate_pct"] == 50.0  # 4 flagged out of 8

    assert ops["high_precision"]["precision"] >= 0.80
    assert ops["high_recall"]["recall"] >= 0.90
    for point in ops.values():
        assert "threshold" in point
        assert "alert_rate_pct" in point
        assert "fp" in point and "fn" in point


def test_select_validation_operating_points_errors() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        select_validation_operating_points([], [])
    with pytest.raises(ValueError, match="equal length"):
        select_validation_operating_points([0, 1], [0.5])


def test_compute_treeshap_and_gain_importance_and_frozen_scoring(tmp_path) -> None:
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1),
            "TransactionDT": np.arange(n) * 1800 + 86400,
            "TransactionAmt": rng.uniform(10.0, 500.0, size=n),
            "ProductCD": pd.Series(rng.choice(["W", "C"], size=n), dtype="str"),
            "R_emaildomain": pd.Series(rng.choice(["gmail.com", None], size=n), dtype="object"),
            "P_emaildomain": pd.Series(rng.choice(["yahoo.com", None], size=n), dtype="object"),
            "DeviceType": pd.Series(rng.choice(["mobile", None], size=n), dtype="object"),
            "dist1": rng.choice([5.0, np.nan], size=n),
            "addr1": rng.choice([100.0, np.nan], size=n),
        }
    )
    df["isFraud"] = ((df["TransactionAmt"] > 280.0) | (df["ProductCD"] == "C")).astype(int)
    df.loc[0, "isFraud"] = 0
    df.loc[1, "isFraud"] = 1

    train_df = df.iloc[:40].copy()
    val_df = df.iloc[40:50].copy()
    test_df = df.iloc[50:].copy()

    train_feat = engineer_features(train_df)
    schema = select_feature_columns(train_feat, missing_threshold=0.90)
    num_cols = [c for c in schema["numeric_cols"] if c != "rel_day"]
    cat_cols = schema["categorical_cols"]

    prep = build_preprocessor(num_cols, cat_cols, model_type="tree")
    X_tr = prep.fit_transform(prepare_model_inputs(train_feat, num_cols, cat_cols))
    y_tr = train_feat["isFraud"].to_numpy()

    model = LGBMClassifier(n_estimators=15, learning_rate=0.1, random_state=42, verbose=-1)
    model.fit(X_tr, y_tr)

    val_feat = engineer_features(val_df)
    X_val = prep.transform(prepare_model_inputs(val_feat, num_cols, cat_cols))
    feature_names = num_cols + cat_cols
    imp_df = compute_treeshap_and_gain_importance(model, X_val, feature_names, top_n=5)
    assert len(imp_df) == 5
    assert list(imp_df.columns) == [
        "feature",
        "mean_abs_treeshap",
        "mean_signed_treeshap",
        "gain_importance",
        "split_count",
    ]
    assert (imp_df["mean_abs_treeshap"] >= 0).all()

    bundle_path = tmp_path / "frozen.joblib"
    joblib.dump(
        {"model": model, "preprocessor": prep, "numeric_cols": num_cols, "categorical_cols": cat_cols},
        bundle_path,
    )
    loaded = joblib.load(bundle_path)
    probs, holdout_metrics = score_bundle_on_split(loaded, test_df, threshold=0.42)
    assert probs.shape == (len(test_df),)
    assert holdout_metrics["threshold"] == 0.42
    assert holdout_metrics["tn"] + holdout_metrics["fp"] + holdout_metrics["fn"] + holdout_metrics["tp"] == len(test_df)
