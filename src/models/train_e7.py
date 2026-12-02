"""Train and persist the selected E7 model, preprocessor, and target encoder."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.load import load_merged_train_data
from src.data.split import chronological_train_val_test_split
from src.features.behavioral import E7_KEY_SPECS, ChronologicalTargetEncoder
from src.features.build_features import DEFAULT_MISSING_INDICATOR_COLS, engineer_features
from src.features.preprocess import build_preprocessor, prepare_model_inputs, select_feature_columns
from src.models.evaluate import select_validation_operating_points
from src.models.train import (
    build_lightgbm_model,
    compute_scale_pos_weight,
    train_and_evaluate_model,
)
from src.utils.config import EVALUATION_DIR, MODELS_DIR, RANDOM_SEED


def train_and_persist_e7_artifacts(
    data_dir: Path | str | None = None,
    models_dir: Path = MODELS_DIR,
    evaluation_dir: Path = EVALUATION_DIR,
    missing_threshold: float = 0.90,
    smoothing: float = 20.0,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train E7 on chronological train split, freeze val threshold, and save artifacts.

    Holdout test data is released immediately after splitting and never accessed.
    """
    merged_df, _ = load_merged_train_data(data_dir=data_dir, validate=True)
    train_df, val_df, test_df = chronological_train_val_test_split(merged_df)
    del merged_df, test_df
    gc.collect()

    train_base = engineer_features(train_df)
    val_base = engineer_features(val_df)
    del train_df, val_df
    gc.collect()

    y_train = train_base["isFraud"].to_numpy(dtype=np.int64)
    y_val = val_base["isFraud"].to_numpy(dtype=np.int64)
    scale_pos_weight = compute_scale_pos_weight(y_train)

    base_schema = select_feature_columns(train_base, missing_threshold=missing_threshold)
    base_num_cols = [c for c in base_schema["numeric_cols"] if c != "rel_day"]
    base_cat_cols = list(base_schema["categorical_cols"])

    encoder = ChronologicalTargetEncoder(smoothing=smoothing, key_specs=E7_KEY_SPECS)
    train_rates = encoder.fit_transform_train(train_base, target_col="isFraud")
    val_rates = encoder.transform(val_base[list(encoder.cols)])

    e7_cols = list(train_rates.columns)
    numeric_cols = base_num_cols + e7_cols

    train_base_inputs = prepare_model_inputs(train_base, base_num_cols, base_cat_cols)
    val_base_inputs = prepare_model_inputs(val_base, base_num_cols, base_cat_cols)
    del train_base, val_base
    gc.collect()

    X_train_raw = pd.concat([train_base_inputs, train_rates.astype(np.float32)], axis=1)
    X_val_raw = pd.concat([val_base_inputs, val_rates.astype(np.float32)], axis=1)
    del train_base_inputs, val_base_inputs, train_rates, val_rates
    gc.collect()

    preprocessor = build_preprocessor(numeric_cols, base_cat_cols, model_type="tree")
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    del X_train_raw, X_val_raw
    gc.collect()

    model = build_lightgbm_model(scale_pos_weight=scale_pos_weight, random_state=random_state)
    fitted_model, y_val_prob, _ = train_and_evaluate_model(
        model, X_train, y_train, X_val, y_val
    )
    del X_train, X_val
    gc.collect()

    val_ops = select_validation_operating_points(y_val, y_val_prob)
    selected_op = val_ops["selected_operating_point"]
    selected_threshold = float(selected_op["threshold"])

    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / "e7_fraud_model.joblib"
    encoder_path = models_dir / "e7_target_encoder.joblib"
    preprocessor_path = models_dir / "e7_preprocessor.joblib"

    metadata = {
        "model_name": "lightgbm_e7",
        "description": "Stage 6.3 E7: Stage 5 LightGBM (no rel_day) + 9 chronological fraud-rate features",
        "random_seed": random_state,
        "missing_threshold": missing_threshold,
        "smoothing": smoothing,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "num_features": len(numeric_cols) + len(base_cat_cols),
        "selection_criterion": "validation_max_f1",
        "selected_threshold": round(selected_threshold, 6),
        "validation_metrics_only": selected_op,
        "holdout_accessed": False,
        "probability_note": (
            "Model trained with scale_pos_weight; scores are uncalibrated ranking scores "
            "thresholded at the validation max-F1 cutoff."
        ),
    }

    bundle = {
        "model": fitted_model,
        "preprocessor": preprocessor,
        "target_encoder": encoder,
        "base_numeric_cols": base_num_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": base_cat_cols,
        "missing_indicator_cols": list(DEFAULT_MISSING_INDICATOR_COLS),
        "threshold": selected_threshold,
        "metadata": metadata,
    }

    joblib.dump(encoder, encoder_path, compress=3)
    joblib.dump(preprocessor, preprocessor_path, compress=3)
    joblib.dump(bundle, bundle_path, compress=3)

    evaluation_dir.mkdir(parents=True, exist_ok=True)
    summary_path = evaluation_dir / "stage7_e7_bundle_metadata.json"
    summary_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "bundle_path": str(bundle_path),
        "encoder_path": str(encoder_path),
        "preprocessor_path": str(preprocessor_path),
        "metadata_path": str(summary_path),
        "metadata": metadata,
    }


if __name__ == "__main__":
    result = train_and_persist_e7_artifacts()
    print(json.dumps(result["metadata"], indent=2))
