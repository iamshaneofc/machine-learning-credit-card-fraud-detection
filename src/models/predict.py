"""Reusable E7 prediction pipeline loading persisted model, preprocessor, and encoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.build_features import (
    DEFAULT_MISSING_INDICATOR_COLS,
    ENGINEERED_FEATURE_NAMES,
    engineer_features,
)
from src.features.preprocess import prepare_model_inputs
from src.utils.config import MODELS_DIR

DEFAULT_E7_MODEL_PATH: Path = MODELS_DIR / "e7_fraud_model.joblib"

REQUIRED_BUNDLE_KEYS: tuple[str, ...] = (
    "model",
    "preprocessor",
    "target_encoder",
    "base_numeric_cols",
    "numeric_cols",
    "categorical_cols",
    "threshold",
)

PROBABILITY_NOTE: str = (
    "Fraud risk score is an uncalibrated ranking score from a weighted LightGBM model; "
    "predicted_class compares this score against the validation-selected threshold."
)


def load_prediction_bundle(model_path: Path | str = DEFAULT_E7_MODEL_PATH) -> dict[str, Any]:
    """Load and validate the persisted E7 model, preprocessor, and target encoder."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Persisted E7 model bundle not found: {path}")

    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load E7 model bundle from {path}: {exc}") from exc

    if not isinstance(bundle, dict):
        raise RuntimeError(f"Invalid model bundle format in {path}: expected dict.")

    missing_keys = [key for key in REQUIRED_BUNDLE_KEYS if key not in bundle]
    if missing_keys:
        raise RuntimeError(f"Model bundle {path} missing required keys: {missing_keys}")

    return bundle


def _derive_has_identity(df: pd.DataFrame) -> np.ndarray:
    identity_cols = [
        col
        for col in df.columns
        if col.startswith("id_") or col in {"DeviceType", "DeviceInfo"}
    ]
    if not identity_cols:
        return np.zeros(len(df), dtype=np.int8)
    has_any = df[identity_cols].notna().any(axis=1)
    return has_any.to_numpy(dtype=np.int8)


def prepare_inference_dataframe(
    transactions: pd.DataFrame | dict[str, Any] | list[dict[str, Any]],
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """Validate incoming transactions and align raw columns for E7 inference."""
    if isinstance(transactions, dict):
        df = pd.DataFrame([transactions])
    elif isinstance(transactions, list):
        if not transactions:
            raise ValueError("Input transaction list cannot be empty.")
        df = pd.DataFrame(transactions)
    elif isinstance(transactions, pd.DataFrame):
        if len(transactions) == 0:
            raise ValueError("Input transaction DataFrame cannot be empty.")
        df = transactions.copy()
    else:
        raise TypeError(
            "transactions must be a dict, list of dicts, or pandas DataFrame."
        )

    for req_col in ("TransactionDT", "TransactionAmt"):
        if req_col not in df.columns:
            raise ValueError(f"Missing required field '{req_col}'.")

    if df["TransactionDT"].isna().any():
        raise ValueError("TransactionDT cannot be null.")
    dt_vals = pd.to_numeric(df["TransactionDT"], errors="raise")
    if not np.isfinite(dt_vals.to_numpy(dtype=np.float64)).all() or (dt_vals < 0).any():
        raise ValueError("TransactionDT must be finite and non-negative.")
    df["TransactionDT"] = dt_vals.astype(np.int64)

    if df["TransactionAmt"].isna().any():
        raise ValueError("TransactionAmt cannot be null.")
    try:
        amt_vals = pd.to_numeric(df["TransactionAmt"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"TransactionAmt must be numeric: {exc}") from exc
    amt_arr = amt_vals.to_numpy(dtype=np.float64)
    if not np.isfinite(amt_arr).all() or (amt_arr < 0).any():
        raise ValueError("TransactionAmt must be finite and non-negative.")
    df["TransactionAmt"] = amt_arr

    # Determine raw columns expected before Stage 4 & E7 feature generation
    engineered_set = set(ENGINEERED_FEATURE_NAMES) | set(bundle["target_encoder"].key_specs.keys())
    raw_numeric = [c for c in bundle["base_numeric_cols"] if c not in engineered_set]
    raw_categorical = [c for c in bundle["categorical_cols"] if c not in engineered_set]
    missing_ind_cols = list(
        bundle.get("missing_indicator_cols", DEFAULT_MISSING_INDICATOR_COLS)
    )
    needed_raw = list(dict.fromkeys(raw_numeric + raw_categorical + missing_ind_cols))

    if "has_identity" in needed_raw and "has_identity" not in df.columns:
        df["has_identity"] = _derive_has_identity(df)

    missing_cols = {
        col: np.nan for col in needed_raw if col not in df.columns
    }
    if missing_cols:
        filler = pd.DataFrame(missing_cols, index=df.index)
        df = pd.concat([df, filler], axis=1)

    return df


def predict_transactions(
    transactions: pd.DataFrame | dict[str, Any] | list[dict[str, Any]],
    bundle: dict[str, Any],
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Score one or more transactions using the frozen E7 pipeline.

    Uses only historical training statistics stored in ``bundle['target_encoder']``
    and never reads future labels.
    """
    used_threshold = float(bundle["threshold"] if threshold is None else threshold)
    if not 0.0 <= used_threshold <= 1.0:
        raise ValueError(f"threshold must lie in [0.0, 1.0], got {used_threshold}.")

    raw_df = prepare_inference_dataframe(transactions, bundle)
    missing_ind_cols = tuple(
        bundle.get("missing_indicator_cols", DEFAULT_MISSING_INDICATOR_COLS)
    )
    feat_df = engineer_features(raw_df, missing_indicator_cols=missing_ind_cols)

    encoder = bundle["target_encoder"]
    rate_df = encoder.transform(feat_df[list(encoder.cols)])
    full_df = pd.concat([feat_df, rate_df], axis=1)

    X_raw = prepare_model_inputs(
        full_df, bundle["numeric_cols"], bundle["categorical_cols"]
    )
    X_transformed = bundle["preprocessor"].transform(X_raw)
    scores = bundle["model"].predict_proba(X_transformed)[:, 1]

    tx_ids = (
        raw_df["TransactionID"].tolist()
        if "TransactionID" in raw_df.columns
        else [None] * len(raw_df)
    )

    predictions: list[dict[str, Any]] = []
    for tx_id, score in zip(tx_ids, scores):
        if tx_id is not None and pd.isna(tx_id):
            clean_id: int | str | None = None
        elif isinstance(tx_id, np.integer):
            clean_id = int(tx_id)
        else:
            clean_id = tx_id

        score_val = float(score)
        predictions.append(
            {
                "transaction_id": clean_id,
                "fraud_risk_score": round(score_val, 6),
                "predicted_class": int(score_val >= used_threshold),
                "threshold": round(used_threshold, 6),
            }
        )
    return predictions


def predict_transaction(
    transaction: dict[str, Any],
    bundle: dict[str, Any],
    threshold: float | None = None,
) -> dict[str, Any]:
    """Score a single transaction dictionary using the frozen E7 pipeline."""
    return predict_transactions(transaction, bundle=bundle, threshold=threshold)[0]
