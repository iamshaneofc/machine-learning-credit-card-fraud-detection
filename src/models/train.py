"""Reproducible Stage 5 model training and validation comparison."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.data.load import load_merged_train_data
from src.data.split import chronological_train_val_test_split
from src.features.build_features import engineer_features
from src.features.preprocess import (
    build_preprocessor,
    prepare_model_inputs,
    select_feature_columns,
)
from src.models.metrics import evaluate_binary_classifier
from src.utils.config import EVALUATION_DIR, MODELS_DIR, RANDOM_SEED


def compute_scale_pos_weight(y_train: Any) -> float:
    """Compute negative-to-positive class ratio strictly from training labels."""
    y_arr = np.asarray(y_train, dtype=np.int64)
    pos_count = int((y_arr == 1).sum())
    neg_count = int((y_arr == 0).sum())
    if pos_count == 0 or neg_count == 0:
        raise ValueError("y_train must contain both positive and negative examples.")
    return float(neg_count / pos_count)


def build_logistic_regression_model(random_state: int = RANDOM_SEED) -> LogisticRegression:
    """Linear baseline with balanced class weights for sparse one-hot inputs."""
    return LogisticRegression(
        class_weight="balanced",
        solver="lbfgs",
        max_iter=2000,
        C=1.0,
        random_state=random_state,
    )


def build_random_forest_model(random_state: int = RANDOM_SEED) -> RandomForestClassifier:
    """Manageable tree baseline with subsample-balanced class weights."""
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=10,
        max_samples=0.5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )


def build_lightgbm_model(
    scale_pos_weight: float,
    random_state: int = RANDOM_SEED,
) -> LGBMClassifier:
    """Gradient-boosted tree model using train-only ``scale_pos_weight``."""
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )


def train_and_evaluate_model(
    model: Any,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    threshold: float = 0.50,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Fit on training data, time inference on validation, and compute metrics."""
    fit_start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_sec = time.perf_counter() - fit_start

    pred_start = time.perf_counter()
    y_prob = model.predict_proba(X_val)[:, 1]
    predict_time_sec = time.perf_counter() - pred_start

    metrics = evaluate_binary_classifier(y_val, y_prob, threshold=threshold)
    metrics["train_time_sec"] = round(train_time_sec, 3)
    metrics["predict_time_sec"] = round(predict_time_sec, 3)
    return model, y_prob, metrics


def save_model_bundle(
    output_path: Path,
    model: Any,
    preprocessor: Any,
    numeric_cols: list[str],
    categorical_cols: list[str],
    metadata: dict[str, Any],
) -> Path:
    """Persist fitted model, preprocessor, and schema metadata with joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "preprocessor": preprocessor,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "metadata": metadata,
    }
    joblib.dump(bundle, output_path, compress=3)
    return output_path


def _fit_transform_split(
    X_train_raw: pd.DataFrame,
    X_val_raw: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    model_type: str,
) -> tuple[Any, Any, Any]:
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, model_type=model_type)
    X_train = preprocessor.fit_transform(X_train_raw[numeric_cols + categorical_cols])
    X_val = preprocessor.transform(X_val_raw[numeric_cols + categorical_cols])
    return preprocessor, X_train, X_val


def run_stage5_experiments(
    data_dir: Path | str | None = None,
    models_dir: Path = MODELS_DIR,
    evaluation_dir: Path = EVALUATION_DIR,
    missing_threshold: float = 0.90,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run Stage 5 model comparisons and ``rel_day`` ablation on train/val only.

    Holdout test data is released immediately after chronological splitting and
    is never used for feature selection, preprocessing, training, or comparison.
    """
    merged_df, _ = load_merged_train_data(data_dir=data_dir, validate=True)
    train_df, val_df, test_df = chronological_train_val_test_split(merged_df)
    del merged_df, test_df
    gc.collect()

    train_feat = engineer_features(train_df)
    val_feat = engineer_features(val_df)
    y_train = train_feat["isFraud"].to_numpy(dtype=np.int64)
    y_val = val_feat["isFraud"].to_numpy(dtype=np.int64)

    schema = select_feature_columns(train_feat, missing_threshold=missing_threshold)
    numeric_cols = schema["numeric_cols"]
    categorical_cols = schema["categorical_cols"]

    X_train_raw = prepare_model_inputs(train_feat, numeric_cols, categorical_cols)
    X_val_raw = prepare_model_inputs(val_feat, numeric_cols, categorical_cols)
    del train_df, val_df, train_feat, val_feat
    gc.collect()

    scale_pos_weight = compute_scale_pos_weight(y_train)
    experiment_config: dict[str, Any] = {
        "random_seed": random_state,
        "missing_threshold": missing_threshold,
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "train_fraud_count": int(y_train.sum()),
        "val_fraud_count": int(y_val.sum()),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "all_features_count": len(numeric_cols) + len(categorical_cols),
    }

    results: list[dict[str, Any]] = []

    # 1. Logistic Regression (sparse one-hot pipeline)
    prep_lin, X_tr_lin, X_va_lin = _fit_transform_split(
        X_train_raw, X_val_raw, numeric_cols, categorical_cols, model_type="linear"
    )
    lr_model, _, lr_metrics = train_and_evaluate_model(
        build_logistic_regression_model(random_state=random_state),
        X_tr_lin,
        y_train,
        X_va_lin,
        y_val,
    )
    lr_record = {
        "model_name": "logistic_regression",
        "feature_set": "all_stage4",
        "num_input_features": len(numeric_cols) + len(categorical_cols),
        "transformed_features": int(X_tr_lin.shape[1]),
        "imbalance_strategy": "class_weight=balanced",
        **lr_metrics,
    }
    results.append(lr_record)
    save_model_bundle(
        models_dir / "stage5_logistic_regression.joblib",
        lr_model,
        prep_lin,
        numeric_cols,
        categorical_cols,
        {**experiment_config, **lr_record},
    )
    del prep_lin, X_tr_lin, X_va_lin, lr_model
    gc.collect()

    # 2 & 3. Random Forest + LightGBM (tree pipeline with all Stage 4 features)
    prep_tree, X_tr_tree, X_va_tree = _fit_transform_split(
        X_train_raw, X_val_raw, numeric_cols, categorical_cols, model_type="tree"
    )

    rf_model, _, rf_metrics = train_and_evaluate_model(
        build_random_forest_model(random_state=random_state),
        X_tr_tree,
        y_train,
        X_va_tree,
        y_val,
    )
    rf_record = {
        "model_name": "random_forest",
        "feature_set": "all_stage4",
        "num_input_features": len(numeric_cols) + len(categorical_cols),
        "transformed_features": int(X_tr_tree.shape[1]),
        "imbalance_strategy": "class_weight=balanced_subsample",
        **rf_metrics,
    }
    results.append(rf_record)
    save_model_bundle(
        models_dir / "stage5_random_forest.joblib",
        rf_model,
        prep_tree,
        numeric_cols,
        categorical_cols,
        {**experiment_config, **rf_record},
    )
    del rf_model
    gc.collect()

    lgbm_all_model, _, lgbm_all_metrics = train_and_evaluate_model(
        build_lightgbm_model(scale_pos_weight=scale_pos_weight, random_state=random_state),
        X_tr_tree,
        y_train,
        X_va_tree,
        y_val,
    )
    lgbm_all_record = {
        "model_name": "lightgbm_all_features",
        "feature_set": "all_stage4",
        "num_input_features": len(numeric_cols) + len(categorical_cols),
        "transformed_features": int(X_tr_tree.shape[1]),
        "imbalance_strategy": f"scale_pos_weight={round(scale_pos_weight, 4)}",
        **lgbm_all_metrics,
    }
    results.append(lgbm_all_record)
    save_model_bundle(
        models_dir / "stage5_lightgbm_all_features.joblib",
        lgbm_all_model,
        prep_tree,
        numeric_cols,
        categorical_cols,
        {**experiment_config, **lgbm_all_record},
    )
    del prep_tree, X_tr_tree, X_va_tree, lgbm_all_model
    gc.collect()

    # 4. LightGBM ablation without rel_day
    numeric_no_day = [col for col in numeric_cols if col != "rel_day"]
    prep_no_day, X_tr_no_day, X_va_no_day = _fit_transform_split(
        X_train_raw, X_val_raw, numeric_no_day, categorical_cols, model_type="tree"
    )
    lgbm_no_day_model, _, lgbm_no_day_metrics = train_and_evaluate_model(
        build_lightgbm_model(scale_pos_weight=scale_pos_weight, random_state=random_state),
        X_tr_no_day,
        y_train,
        X_va_no_day,
        y_val,
    )
    lgbm_no_day_record = {
        "model_name": "lightgbm_no_rel_day",
        "feature_set": "without_rel_day",
        "num_input_features": len(numeric_no_day) + len(categorical_cols),
        "transformed_features": int(X_tr_no_day.shape[1]),
        "imbalance_strategy": f"scale_pos_weight={round(scale_pos_weight, 4)}",
        **lgbm_no_day_metrics,
    }
    results.append(lgbm_no_day_record)
    save_model_bundle(
        models_dir / "stage5_lightgbm_no_rel_day.joblib",
        lgbm_no_day_model,
        prep_no_day,
        numeric_no_day,
        categorical_cols,
        {**experiment_config, **lgbm_no_day_record},
    )
    del prep_no_day, X_tr_no_day, X_va_no_day, lgbm_no_day_model
    gc.collect()

    comparison_df = pd.DataFrame(results).sort_values(by="pr_auc", ascending=False)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    csv_path = evaluation_dir / "stage5_model_comparison.csv"
    json_path = evaluation_dir / "stage5_model_comparison.json"
    comparison_df.to_csv(csv_path, index=False)

    ablation_delta_pr_auc = round(
        lgbm_all_record["pr_auc"] - lgbm_no_day_record["pr_auc"], 6
    )
    ablation_summary = {
        "pr_auc_with_rel_day": lgbm_all_record["pr_auc"],
        "pr_auc_without_rel_day": lgbm_no_day_record["pr_auc"],
        "pr_auc_delta_with_minus_without": ablation_delta_pr_auc,
        "rel_day_improved_val_pr_auc": ablation_delta_pr_auc > 0,
    }
    summary_payload = {
        "experiment_config": {
            **experiment_config,
            "pr_auc_definition": "sklearn.metrics.average_precision_score (Average Precision, AP)",
        },
        "hyperparameters": {
            "logistic_regression": build_logistic_regression_model(random_state).get_params(),
            "random_forest": build_random_forest_model(random_state).get_params(),
            "lightgbm": build_lightgbm_model(scale_pos_weight, random_state).get_params(),
        },
        "rel_day_ablation": ablation_summary,
        "results": comparison_df.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return summary_payload


if __name__ == "__main__":
    summary = run_stage5_experiments()
    print(pd.DataFrame(summary["results"]).to_string(index=False))
    print("\nrel_day ablation:", summary["rel_day_ablation"])
