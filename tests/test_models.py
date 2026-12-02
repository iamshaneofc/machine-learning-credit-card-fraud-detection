"""Unit tests for Stage 5 metrics, model training, and persistence."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import engineer_features
from src.features.preprocess import build_preprocessor, prepare_model_inputs, select_feature_columns
from src.models.metrics import evaluate_binary_classifier
from src.models.train import (
    build_lightgbm_model,
    build_logistic_regression_model,
    build_random_forest_model,
    compute_scale_pos_weight,
    save_model_bundle,
    train_and_evaluate_model,
)


def _synthetic_splits(n_train: int = 80, n_val: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)

    def _make(n: int, dt_start: int) -> pd.DataFrame:
        amt = rng.uniform(5.0, 400.0, size=n)
        prod = rng.choice(["W", "C", "H"], size=n, p=[0.6, 0.25, 0.15])
        # Construct deterministic signal so models can learn non-trivial separation
        logits = 0.015 * amt + np.where(prod == "C", 2.0, -1.5) - 3.0
        probs = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.uniform(size=n) < probs).astype(int)
        # Guarantee both classes appear
        y[0] = 0
        y[1] = 1
        return pd.DataFrame(
            {
                "TransactionID": np.arange(dt_start, dt_start + n),
                "TransactionDT": np.arange(n) * 3600 + dt_start,
                "TransactionAmt": amt,
                "ProductCD": pd.Series(prod, dtype="str"),
                "R_emaildomain": pd.Series(
                    rng.choice(["gmail.com", None], size=n), dtype="object"
                ),
                "P_emaildomain": pd.Series(
                    rng.choice(["yahoo.com", "gmail.com", None], size=n), dtype="object"
                ),
                "DeviceType": pd.Series(
                    rng.choice(["mobile", "desktop", None], size=n), dtype="object"
                ),
                "dist1": rng.choice([5.0, 20.0, np.nan], size=n),
                "addr1": rng.choice([100.0, 200.0, np.nan], size=n),
                "isFraud": y,
            }
        )

    return _make(n_train, 86400), _make(n_val, 500000)


def test_evaluate_binary_classifier_exact_metrics() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.4, 0.9])

    metrics = evaluate_binary_classifier(y_true, y_prob, threshold=0.50)
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_evaluate_binary_classifier_validation_errors() -> None:
    with pytest.raises(ValueError, match="threshold"):
        evaluate_binary_classifier([0, 1], [0.2, 0.8], threshold=1.5)
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_binary_classifier([0, 1], [0.2])
    with pytest.raises(ValueError, match="NaN"):
        evaluate_binary_classifier([0, 1], [0.2, np.nan])
    with pytest.raises(ValueError, match="within"):
        evaluate_binary_classifier([0, 1], [0.2, 1.2])
    with pytest.raises(ValueError, match="both"):
        evaluate_binary_classifier([0, 0], [0.1, 0.2])


def test_compute_scale_pos_weight() -> None:
    assert compute_scale_pos_weight([0, 0, 0, 1]) == 3.0
    with pytest.raises(ValueError):
        compute_scale_pos_weight([0, 0, 0])


@pytest.mark.parametrize("model_kind", ["linear", "rf", "lgbm", "lgbm_no_day"])
def test_stage5_models_train_evaluate_and_persist(model_kind: str, tmp_path) -> None:
    train_raw, val_raw = _synthetic_splits()
    train_feat = engineer_features(train_raw)
    val_feat = engineer_features(val_raw)

    y_train = train_feat["isFraud"].to_numpy()
    y_val = val_feat["isFraud"].to_numpy()
    schema = select_feature_columns(train_feat, missing_threshold=0.90)

    num_cols = list(schema["numeric_cols"])
    cat_cols = list(schema["categorical_cols"])
    if model_kind == "lgbm_no_day":
        num_cols = [c for c in num_cols if c != "rel_day"]
        assert "rel_day" not in num_cols

    prep_type = "linear" if model_kind == "linear" else "tree"
    preprocessor = build_preprocessor(num_cols, cat_cols, model_type=prep_type)

    X_train_df = prepare_model_inputs(train_feat, num_cols, cat_cols)
    X_val_df = prepare_model_inputs(val_feat, num_cols, cat_cols)
    X_train = preprocessor.fit_transform(X_train_df)
    X_val = preprocessor.transform(X_val_df)

    spw = compute_scale_pos_weight(y_train)
    if model_kind == "linear":
        model = build_logistic_regression_model()
    elif model_kind == "rf":
        model = build_random_forest_model()
    else:
        model = build_lightgbm_model(scale_pos_weight=spw)

    fitted, probs, metrics = train_and_evaluate_model(model, X_train, y_train, X_val, y_val)
    assert probs.shape == (len(y_val),)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    assert metrics["train_time_sec"] >= 0.0
    assert metrics["predict_time_sec"] >= 0.0
    assert metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"] == len(y_val)

    bundle_path = tmp_path / f"{model_kind}.joblib"
    save_model_bundle(bundle_path, fitted, preprocessor, num_cols, cat_cols, {"seed": 42})
    loaded = joblib.load(bundle_path)
    X_val_reloaded = loaded["preprocessor"].transform(X_val_df)
    probs_reloaded = loaded["model"].predict_proba(X_val_reloaded)[:, 1]
    assert np.allclose(probs, probs_reloaded)
