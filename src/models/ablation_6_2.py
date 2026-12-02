"""Stage 6.2 historical fraud-rate feature isolation experiments (E0, E5, E6)."""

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
from src.features.behavioral import (
    E5_KEY_SPECS,
    E6_KEY_SPECS,
    build_historical_fraud_rate_features,
)
from src.features.build_features import engineer_features
from src.features.preprocess import build_preprocessor, prepare_model_inputs, select_feature_columns
from src.models.ablation_6_1 import _summarize_experiment
from src.models.train import (
    build_lightgbm_model,
    compute_scale_pos_weight,
    train_and_evaluate_model,
)
from src.utils.config import EVALUATION_DIR, FIGURES_DIR, MODELS_DIR, RANDOM_SEED


def _save_stage6_2_plot(
    y_val: np.ndarray,
    prob_curves: dict[str, tuple[np.ndarray, float]],
    figures_dir: Path,
) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = ["#4C78A8", "#54A24B", "#E45756"]

    for color, (label, (probs, ap_val)) in zip(colors, prob_curves.items()):
        p, r, _ = precision_recall_curve(y_val, probs)
        ax.plot(r, p, label=f"{label} (AP={ap_val:.4f})", color=color, lw=2.0)

    ax.axvline(0.80, color="gray", linestyle="--", lw=1.2, label="Target Recall = 0.80")
    ax.axhline(0.50, color="black", linestyle=":", lw=1.2, label="Target Precision = 0.50")
    ax.set_title("Stage 6.2 Historical Fraud-Rate Isolation PR Curves (E0, E5, E6)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = figures_dir / "eval_6_2_fraud_rate_pr_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_stage6_2_ablation(
    baseline_bundle_path: Path = MODELS_DIR / "stage5_lightgbm_no_rel_day.joblib",
    evaluation_dir: Path = EVALUATION_DIR,
    figures_dir: Path = FIGURES_DIR,
    data_dir: Path | str | None = None,
    missing_threshold: float = 0.90,
    smoothing: float = 20.0,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run E0, E5, and E6 strictly on chronological train/val without E1-E3 features."""
    if not baseline_bundle_path.is_file():
        raise FileNotFoundError(f"Baseline model bundle not found: {baseline_bundle_path}")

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

    results: list[dict[str, Any]] = []
    prob_curves: dict[str, tuple[np.ndarray, float]] = {}

    # E0: Frozen Stage 5 baseline unchanged
    baseline_bundle = joblib.load(baseline_bundle_path)
    X_val_e0 = prepare_model_inputs(
        val_base, baseline_bundle["numeric_cols"], baseline_bundle["categorical_cols"]
    )
    X_val_e0_t = baseline_bundle["preprocessor"].transform(X_val_e0)
    t0 = time.perf_counter()
    y_val_prob_e0 = baseline_bundle["model"].predict_proba(X_val_e0_t)[:, 1]
    e0_pred_time = time.perf_counter() - t0
    e0_train_time = float(baseline_bundle.get("metadata", {}).get("train_time_sec", 0.0))

    e0_record = _summarize_experiment(
        name="E0",
        description="Existing Stage 5 LightGBM baseline (no rel_day)",
        num_features=len(baseline_bundle["numeric_cols"]) + len(baseline_bundle["categorical_cols"]),
        added_features=0,
        y_val=y_val,
        y_val_prob=y_val_prob_e0,
        train_time_sec=e0_train_time,
        predict_time_sec=e0_pred_time,
    )
    results.append(e0_record)
    prob_curves["E0 Baseline"] = (y_val_prob_e0, e0_record["ap"])
    del baseline_bundle, X_val_e0, X_val_e0_t
    gc.collect()

    # Pre-prepare shared E0 raw inputs without E1-E3 features
    train_base_inputs = prepare_model_inputs(train_base, base_num_cols, base_cat_cols)
    val_base_inputs = prepare_model_inputs(val_base, base_num_cols, base_cat_cols)

    experiments = [
        (
            "E5",
            "E0 + 6 single-column chronological fraud-rate features",
            E5_KEY_SPECS,
        ),
        (
            "E6",
            "E0 + 3 composite-key chronological fraud-rate features",
            E6_KEY_SPECS,
        ),
    ]

    for exp_name, desc, key_specs in experiments:
        tr_rates, va_rates = build_historical_fraud_rate_features(
            train_base, val_base, key_specs=key_specs, smoothing=smoothing
        )
        added_cols = list(tr_rates.columns)
        num_cols = base_num_cols + added_cols

        X_tr_raw = pd.concat([train_base_inputs, tr_rates.astype(np.float32)], axis=1)
        X_va_raw = pd.concat([val_base_inputs, va_rates.astype(np.float32)], axis=1)
        del tr_rates, va_rates

        prep = build_preprocessor(num_cols, base_cat_cols, model_type="tree")
        X_tr = prep.fit_transform(X_tr_raw)
        X_va = prep.transform(X_va_raw)
        del X_tr_raw, X_va_raw
        gc.collect()

        model = build_lightgbm_model(scale_pos_weight=scale_pos_weight, random_state=random_state)
        _, y_va_prob, metrics = train_and_evaluate_model(model, X_tr, y_train, X_va, y_val)

        rec = _summarize_experiment(
            name=exp_name,
            description=desc,
            num_features=len(num_cols) + len(base_cat_cols),
            added_features=len(added_cols),
            y_val=y_val,
            y_val_prob=y_va_prob,
            train_time_sec=metrics["train_time_sec"],
            predict_time_sec=metrics["predict_time_sec"],
        )
        results.append(rec)
        prob_curves[exp_name] = (y_va_prob, rec["ap"])
        del prep, X_tr, X_va, model
        gc.collect()

    plot_path = _save_stage6_2_plot(y_val, prob_curves, figures_dir)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(evaluation_dir / "stage6_2_ablation.csv", index=False)

    payload = {
        "experiment": "Stage 6.2 Historical Fraud-Rate Feature Isolation (E0, E5, E6)",
        "random_seed": random_state,
        "smoothing": smoothing,
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "val_fraud_count": int(y_val.sum()),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "e5_features": list(E5_KEY_SPECS.keys()),
        "e6_features": list(E6_KEY_SPECS.keys()),
        "holdout_accessed": False,
        "plot_file": plot_path.name,
        "results": results,
    }
    (evaluation_dir / "stage6_2_ablation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    summary = run_stage6_2_ablation()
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
