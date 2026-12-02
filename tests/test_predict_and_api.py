"""Automated tests for Stage 7 E7 prediction pipeline and FastAPI service."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
import pytest

from app.main import create_app
from src.features.behavioral import E7_KEY_SPECS, ChronologicalTargetEncoder
from src.features.build_features import DEFAULT_MISSING_INDICATOR_COLS, engineer_features
from src.features.preprocess import build_preprocessor, prepare_model_inputs, select_feature_columns
from src.models.predict import (
    load_prediction_bundle,
    predict_transaction,
    predict_transactions,
)


def _create_persisted_e7_bundle(bundle_path: Path) -> Path:
    rng = np.random.default_rng(42)
    n = 80
    train_df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1),
            "TransactionDT": np.arange(n) * 1800 + 86400,
            "TransactionAmt": rng.uniform(5.0, 500.0, size=n),
            "ProductCD": pd.Series(rng.choice(["W", "C", "H"], size=n), dtype="str"),
            "card1": rng.choice([1001, 1002, 1003], size=n),
            "card2": rng.choice([111.0, 222.0, np.nan], size=n),
            "addr1": rng.choice([315.0, 400.0, np.nan], size=n),
            "P_emaildomain": pd.Series(
                rng.choice(["gmail.com", "yahoo.com", None], size=n), dtype="object"
            ),
            "R_emaildomain": pd.Series(
                rng.choice(["gmail.com", None], size=n), dtype="object"
            ),
            "DeviceType": pd.Series(rng.choice(["mobile", "desktop", None], size=n), dtype="object"),
            "dist1": rng.choice([5.0, 15.0, np.nan], size=n),
            "V1": rng.normal(size=n),
        }
    )
    train_df["has_identity"] = train_df["DeviceType"].notna().astype("int8")
    train_df["isFraud"] = ((train_df["TransactionAmt"] > 260.0) | (train_df["ProductCD"] == "C")).astype(int)
    train_df.loc[0, "isFraud"] = 0
    train_df.loc[1, "isFraud"] = 1

    train_base = engineer_features(train_df)
    schema = select_feature_columns(train_base, missing_threshold=0.90)
    base_num_cols = [c for c in schema["numeric_cols"] if c != "rel_day"]
    cat_cols = list(schema["categorical_cols"])

    encoder = ChronologicalTargetEncoder(smoothing=10.0, key_specs=E7_KEY_SPECS)
    tr_rates = encoder.fit_transform_train(train_base, target_col="isFraud")

    numeric_cols = base_num_cols + list(tr_rates.columns)
    X_raw = pd.concat(
        [prepare_model_inputs(train_base, base_num_cols, cat_cols), tr_rates.astype(np.float32)],
        axis=1,
    )
    prep = build_preprocessor(numeric_cols, cat_cols, model_type="tree")
    X_tr = prep.fit_transform(X_raw)
    y_tr = train_base["isFraud"].to_numpy()

    model = LGBMClassifier(n_estimators=20, learning_rate=0.1, random_state=42, verbose=-1)
    model.fit(X_tr, y_tr)

    bundle = {
        "model": model,
        "preprocessor": prep,
        "target_encoder": encoder,
        "base_numeric_cols": base_num_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": cat_cols,
        "missing_indicator_cols": list(DEFAULT_MISSING_INDICATOR_COLS),
        "threshold": 0.50,
        "metadata": {"model_name": "lightgbm_e7", "random_seed": 42},
    }
    joblib.dump(bundle, bundle_path)
    return bundle_path


def test_predict_pipeline_handles_partial_unseen_and_batch(tmp_path: Path) -> None:
    bundle_path = _create_persisted_e7_bundle(tmp_path / "e7_bundle.joblib")
    bundle = load_prediction_bundle(bundle_path)

    # Minimal payload missing optional V1, card2, addr1, DeviceType, R_emaildomain, etc.
    minimal_tx = {
        "TransactionID": 90001,
        "TransactionDT": 500000,
        "TransactionAmt": 125.50,
        "ProductCD": "UNSEEN_PRODUCT",
        "card1": 999999,
        "P_emaildomain": "unseen.example",
    }
    pred_single = predict_transaction(minimal_tx, bundle=bundle)
    assert pred_single["transaction_id"] == 90001
    assert 0.0 <= pred_single["fraud_risk_score"] <= 1.0
    assert pred_single["predicted_class"] in (0, 1)
    assert pred_single["threshold"] == 0.5

    # Determinism across single dict and batch DataFrame
    batch_df = pd.DataFrame([minimal_tx, {"TransactionDT": 500500, "TransactionAmt": 25.0}])
    preds_batch = predict_transactions(batch_df, bundle=bundle)
    assert len(preds_batch) == 2
    assert preds_batch[0] == pred_single
    assert preds_batch[1]["transaction_id"] is None


def test_predict_pipeline_validation_and_loading_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_prediction_bundle(tmp_path / "does_not_exist.joblib")

    bad_file = tmp_path / "corrupt.joblib"
    bad_file.write_text("not a joblib archive", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Failed to load"):
        load_prediction_bundle(bad_file)

    incomplete = tmp_path / "incomplete.joblib"
    joblib.dump({"model": None}, incomplete)
    with pytest.raises(RuntimeError, match="missing required keys"):
        load_prediction_bundle(incomplete)

    bundle = load_prediction_bundle(_create_persisted_e7_bundle(tmp_path / "e7.joblib"))
    with pytest.raises(ValueError, match="TransactionDT"):
        predict_transaction({"TransactionDT": None, "TransactionAmt": 10.0}, bundle=bundle)
    with pytest.raises(ValueError, match="empty"):
        predict_transactions([], bundle=bundle)


@pytest.mark.parametrize(
    "invalid_amt",
    ["abc", None, float("nan"), float("inf"), float("-inf"), -10.0],
)
def test_predict_pipeline_rejects_invalid_transaction_amt(tmp_path: Path, invalid_amt) -> None:
    bundle = load_prediction_bundle(_create_persisted_e7_bundle(tmp_path / "e7_amt.joblib"))
    with pytest.raises(ValueError, match="TransactionAmt"):
        predict_transaction({"TransactionDT": 100, "TransactionAmt": invalid_amt}, bundle=bundle)

    valid_int = predict_transaction({"TransactionDT": 100, "TransactionAmt": 50}, bundle=bundle)
    valid_float = predict_transaction({"TransactionDT": 100, "TransactionAmt": 50.0}, bundle=bundle)
    assert valid_int["fraud_risk_score"] == valid_float["fraud_risk_score"]
    assert 0.0 <= valid_float["fraud_risk_score"] <= 1.0


def test_fastapi_endpoints_valid_invalid_and_missing_model(tmp_path: Path) -> None:
    bundle_path = _create_persisted_e7_bundle(tmp_path / "e7_api.joblib")
    app = create_app(model_path=bundle_path)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert health_body["status"] == "ok"
        assert health_body["model_loaded"] is True
        assert health_body["threshold"] == 0.5

        # Valid minimal payload with unseen categories and omitted fields
        pred_resp = client.post(
            "/predict",
            json={
                "TransactionID": 12345,
                "TransactionDT": 900000,
                "TransactionAmt": 310.0,
                "ProductCD": "NEW_CHANNEL",
                "card1": 77777,
                "DeviceType": "mobile",
            },
        )
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["transaction_id"] == 12345
        assert 0.0 <= body["fraud_risk_score"] <= 1.0
        assert body["predicted_class"] in (0, 1)
        assert body["model_name"] == "lightgbm_e7"

        # Invalid negative amount -> 422
        bad_amt = client.post(
            "/predict",
            json={"TransactionDT": 900000, "TransactionAmt": -1.0},
        )
        assert bad_amt.status_code == 422

        # Missing required TransactionDT -> 422
        missing_dt = client.post("/predict", json={"TransactionAmt": 50.0})
        assert missing_dt.status_code == 422

        # Non-finite extra numeric value -> 422 (send raw JSON so client doesn't reject NaN first)
        nan_extra = client.post(
            "/predict",
            content='{"TransactionDT": 900000, "TransactionAmt": 50.0, "V1": NaN}',
            headers={"Content-Type": "application/json"},
        )
        assert nan_extra.status_code == 422

        # Invalid numeric type -> 422
        bad_card = client.post(
            "/predict",
            json={"TransactionDT": 900000, "TransactionAmt": 50.0, "card1": "invalid_int"},
        )
        assert bad_card.status_code == 422

    # Missing model bundle -> 503 on both /health and /predict
    broken_app = create_app(model_path=tmp_path / "missing_bundle.joblib")
    with TestClient(broken_app) as broken_client:
        assert broken_client.get("/health").status_code == 503
        assert (
            broken_client.post(
                "/predict", json={"TransactionDT": 900000, "TransactionAmt": 50.0}
            ).status_code
            == 503
        )
