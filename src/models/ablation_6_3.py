"""Stage 6.3 combined historical fraud-rate experiment (E7 = E5 + E6 on E0)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.data.load import load_merged_train_data
from src.data.split import chronological_train_val_test_split
from src.features.behavioral import E7_KEY_SPECS, build_historical_fraud_rate_features
from src.features.build_features import engineer_features
from src.features.preprocess import build_preprocessor, prepare_model_inputs, select_feature_columns
from src.models.ablation_6_1 import _summarize_experiment
from src.models.train import (
    build_lightgbm_model,
    compute_scale_pos_weight,
    train_and_evaluate_model,
)
from src.utils.config import EVALUATION_DIR, FIGURES_DIR, MODELS_DIR, RANDOM_SEED


def _save_stage6_3_plot(
    y_val: np.ndarray,
    e0_probs: np.ndarray,
    e0_ap: float,
    e7_probs: np.ndarray,
    e7_ap: float,
    figures_dir: Path,
) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    p0, r0, _ = precision_recall_curve(y_val, e0_probs)
    p7, r7, _ = precision_recall_curve(y_val, e7_probs)
    ax.plot(r0, p0, label=f"E0 Baseline (AP={e0_ap:.4f})", color="#4C78A8", lw=2.0)
    ax.plot(r7, p7, label=f"E7 Combined 9 Fraud Rates (AP={e7_ap:.4f})", color="#E45756", lw=2.0)

    ax.axvline(0.80, color="gray", linestyle="--", lw=1.2, label="Target Recall = 0.80")
    ax.axhline(0.50, color="black", linestyle=":", lw=1.2, label="Target Precision = 0.50")
    ax.set_title("Stage 6.3 Validation PR Curve: E0 vs. E7 (Combined Fraud Rates)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = figures_dir / "eval_6_3_combined_pr_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_stage6_3_ablation(
    stage6_2_json_path: Path = EVALUATION_DIR / "stage6_2_ablation.json",
    baseline_bundle_path: Path = MODELS_DIR / "stage5_lightgbm_no_rel_day.joblib",
    evaluation_dir: Path = EVALUATION_DIR,
    figures_dir: Path = FIGURES_DIR,
    data_dir: Path | str | None = None,
    missing_threshold: float = 0.90,
    smoothing: float = 20.0,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run E7 (E0 + 9 historical fraud-rate features) and compare with E0, E5, E6."""
    if not stage6_2_json_path.is_file():
        raise FileNotFoundError(f"Stage 6.2 results not found: {stage6_2_json_path}")
    if not baseline_bundle_path.is_file():
        raise FileNotFoundError(f"Baseline model bundle not found: {baseline_bundle_path}")

    stage6_2_payload = json.loads(stage6_2_json_path.read_text(encoding="utf-8"))
    preserved_results = {
        rec["experiment"]: rec for rec in stage6_2_payload["results"]
    }
    for req_exp in ("E0", "E5", "E6"):
        if req_exp not in preserved_results:
            raise KeyError(f"Expected '{req_exp}' in {stage6_2_json_path}")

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

    # Score frozen E0 bundle only for the PR curve plot (E0 metrics remain from stage6_2)
    baseline_bundle = joblib.load(baseline_bundle_path)
    X_val_e0 = prepare_model_inputs(
        val_base, baseline_bundle["numeric_cols"], baseline_bundle["categorical_cols"]
    )
    e0_probs = baseline_bundle["model"].predict_proba(
        baseline_bundle["preprocessor"].transform(X_val_e0)
    )[:, 1]
    del baseline_bundle, X_val_e0
    gc.collect()

    # E7: E0 + all 9 historical fraud-rate features (6 single-key + 3 composite-key)
    tr_rates, va_rates = build_historical_fraud_rate_features(
        train_base, val_base, key_specs=E7_KEY_SPECS, smoothing=smoothing
    )
    added_cols = list(tr_rates.columns)
    num_cols = base_num_cols + added_cols

    train_base_inputs = prepare_model_inputs(train_base, base_num_cols, base_cat_cols)
    val_base_inputs = prepare_model_inputs(val_base, base_num_cols, base_cat_cols)
    del train_base, val_base
    gc.collect()

    X_tr_raw = pd.concat([train_base_inputs, tr_rates.astype(np.float32)], axis=1)
    X_va_raw = pd.concat([val_base_inputs, va_rates.astype(np.float32)], axis=1)
    del train_base_inputs, val_base_inputs, tr_rates, va_rates
    gc.collect()

    prep = build_preprocessor(num_cols, base_cat_cols, model_type="tree")
    X_tr = prep.fit_transform(X_tr_raw)
    X_va = prep.transform(X_va_raw)
    del X_tr_raw, X_va_raw
    gc.collect()

    model = build_lightgbm_model(scale_pos_weight=scale_pos_weight, random_state=random_state)
    _, e7_probs, e7_metrics = train_and_evaluate_model(model, X_tr, y_train, X_va, y_val)

    e7_record = _summarize_experiment(
        name="E7",
        description="E0 + 9 combined chronological fraud-rate features (E5 + E6)",
        num_features=len(num_cols) + len(base_cat_cols),
        added_features=len(added_cols),
        y_val=y_val,
        y_val_prob=e7_probs,
        train_time_sec=e7_metrics["train_time_sec"],
        predict_time_sec=e7_metrics["predict_time_sec"],
    )

    plot_path = _save_stage6_3_plot(
        y_val=y_val,
        e0_probs=e0_probs,
        e0_ap=preserved_results["E0"]["ap"],
        e7_probs=e7_probs,
        e7_ap=e7_record["ap"],
        figures_dir=figures_dir,
    )

    results = [
        preserved_results["E0"],
        preserved_results["E5"],
        preserved_results["E6"],
        e7_record,
    ]

    evaluation_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(evaluation_dir / "stage6_3_ablation.csv", index=False)

    payload = {
        "experiment": "Stage 6.3 Combined Historical Fraud-Rate Experiment (E0, E5, E6, E7)",
        "random_seed": random_state,
        "smoothing": smoothing,
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "val_fraud_count": int(y_val.sum()),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "e7_features": list(E7_KEY_SPECS.keys()),
        "holdout_accessed": False,
        "plot_file": plot_path.name,
        "results": results,
    }
    (evaluation_dir / "stage6_3_ablation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    summary = run_stage6_3_ablation()
    cols = [
        "experiment",
        "num_features",
        "ap",
        "roc_auc",
        "max_f1_threshold",
        "precision",
        "recall",
        "f1",
        "fp",
        "fn",
        "alert_rate_pct",
        "precision_at_80_recall",
        "recall_at_50_precision",
        "meets_80_recall_and_50_precision",
    ]
    print(pd.DataFrame(summary["results"])[cols].to_string(index=False))
