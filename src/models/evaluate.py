"""Stage 6 validation threshold selection, TreeSHAP interpretability, and final holdout evaluation."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data.load import load_merged_train_data
from src.data.split import chronological_train_val_test_split, summarize_splits
from src.features.build_features import DEFAULT_MISSING_INDICATOR_COLS, engineer_features
from src.features.preprocess import prepare_model_inputs
from src.models.metrics import evaluate_binary_classifier
from src.utils.config import EVALUATION_DIR, FIGURES_DIR, MODELS_DIR, RANDOM_SEED


def _evaluate_with_alert_rate(
    y_true: Any,
    y_prob: Any,
    threshold: float,
) -> dict[str, Any]:
    metrics = evaluate_binary_classifier(y_true, y_prob, threshold=threshold)
    n_rows = len(y_true)
    flagged = metrics["tp"] + metrics["fp"]
    metrics["alert_rate_pct"] = round((flagged / n_rows * 100.0), 4) if n_rows else 0.0
    return metrics


def select_validation_operating_points(
    y_val: Any,
    y_val_prob: Any,
    high_precision_floor: float = 0.70,
    high_recall_floor: float = 0.75,
) -> dict[str, Any]:
    """Select max-F1 threshold and reference operating points from precision_recall_curve.

    Uses actual predicted probability thresholds on validation data only.
    Threshold selection chooses a cutoff on model scores and does not calibrate
    the underlying probabilities.
    """
    y_true_arr = np.asarray(y_val, dtype=np.int64)
    y_prob_arr = np.asarray(y_val_prob, dtype=np.float64)
    if len(y_true_arr) != len(y_prob_arr) or len(y_true_arr) == 0:
        raise ValueError("y_val and y_val_prob must be non-empty and equal length.")

    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1_scores = np.where(denom > 0.0, (2.0 * p * r) / denom, 0.0)

    best_idx = int(np.argmax(f1_scores))
    max_f1_threshold = float(thresholds[best_idx])
    max_f1_metrics = _evaluate_with_alert_rate(y_true_arr, y_prob_arr, max_f1_threshold)

    # Higher-precision point: maximize recall subject to precision >= floor (fallback to max precision)
    hp_mask = p >= high_precision_floor
    if np.any(hp_mask):
        hp_candidates = np.where(hp_mask)[0]
        hp_idx = int(hp_candidates[np.argmax(r[hp_candidates])])
    else:
        hp_idx = int(np.argmax(p))
    high_precision_metrics = _evaluate_with_alert_rate(
        y_true_arr, y_prob_arr, float(thresholds[hp_idx])
    )

    # Higher-recall point: maximize precision subject to recall >= floor (fallback to max recall)
    hr_mask = r >= high_recall_floor
    if np.any(hr_mask):
        hr_candidates = np.where(hr_mask)[0]
        hr_idx = int(hr_candidates[np.argmax(p[hr_candidates])])
    else:
        hr_idx = int(np.argmax(r))
    high_recall_metrics = _evaluate_with_alert_rate(
        y_true_arr, y_prob_arr, float(thresholds[hr_idx])
    )

    default_metrics = _evaluate_with_alert_rate(y_true_arr, y_prob_arr, 0.50)

    return {
        "selected_operating_point": {"name": "max_f1", **max_f1_metrics},
        "operating_points": {
            "default_0_50": default_metrics,
            "max_f1": max_f1_metrics,
            "high_precision": high_precision_metrics,
            "high_recall": high_recall_metrics,
        },
        "curve_summary": {
            "num_thresholds": int(len(thresholds)),
            "high_precision_floor": float(high_precision_floor),
            "high_recall_floor": float(high_recall_floor),
        },
    }


def compute_treeshap_and_gain_importance(
    model: Any,
    X_sample: Any,
    feature_names: list[str],
    top_n: int = 15,
) -> pd.DataFrame:
    """Compute LightGBM gain importance and mean |TreeSHAP| via pred_contrib=True."""
    if X_sample.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: X_sample has {X_sample.shape[1]}, names has {len(feature_names)}."
        )

    contribs = np.asarray(model.predict(X_sample, pred_contrib=True), dtype=np.float64)
    if contribs.shape[1] != len(feature_names) + 1:
        raise ValueError(
            f"Unexpected pred_contrib shape {contribs.shape}; expected {len(feature_names) + 1} columns."
        )

    shap_values = contribs[:, :-1]
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    mean_signed_shap = shap_values.mean(axis=0)

    booster = model.booster_
    gain_importance = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
    split_importance = np.asarray(booster.feature_importance(importance_type="split"), dtype=np.int64)

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_treeshap": np.round(mean_abs_shap, 6),
            "mean_signed_treeshap": np.round(mean_signed_shap, 6),
            "gain_importance": np.round(gain_importance, 2),
            "split_count": split_importance,
        }
    ).sort_values(by=["mean_abs_treeshap", "gain_importance"], ascending=[False, False])

    return df.head(top_n).reset_index(drop=True)


def score_bundle_on_split(
    bundle: dict[str, Any],
    split_df: pd.DataFrame,
    threshold: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply frozen feature engineering, preprocessor, model, and threshold to a split."""
    feat_df = engineer_features(split_df)
    y_true = feat_df["isFraud"].to_numpy(dtype=np.int64)
    X_raw = prepare_model_inputs(
        feat_df, bundle["numeric_cols"], bundle["categorical_cols"]
    )
    del feat_df

    X_transformed = bundle["preprocessor"].transform(X_raw)
    del X_raw

    y_prob = bundle["model"].predict_proba(X_transformed)[:, 1]
    metrics = _evaluate_with_alert_rate(y_true, y_prob, threshold=threshold)
    return y_prob, metrics


def _save_evaluation_plots(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    y_test: np.ndarray,
    y_test_prob: np.ndarray,
    operating_points: dict[str, dict[str, Any]],
    holdout_metrics: dict[str, Any],
    importance_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    selected = operating_points["max_f1"]

    # 1. PR and ROC curves (Validation vs Holdout)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    p_val, r_val, _ = precision_recall_curve(y_val, y_val_prob)
    p_test, r_test, _ = precision_recall_curve(y_test, y_test_prob)
    axes[0].plot(r_val, p_val, label=f"Validation (AP={selected['pr_auc']:.4f})", color="#4C78A8", lw=2)
    axes[0].plot(r_test, p_test, label=f"Holdout Test (AP={holdout_metrics['pr_auc']:.4f})", color="#E45756", lw=2)
    axes[0].scatter([selected["recall"]], [selected["precision"]], color="#2CA02C", s=65, zorder=5, label=f"Val Max-F1 (t={selected['threshold']:.3f})")
    axes[0].scatter([holdout_metrics["recall"]], [holdout_metrics["precision"]], color="#D62728", marker="D", s=60, zorder=5, label="Holdout @ Frozen t")
    axes[0].set_title("Precision-Recall Curve (Validation vs. Holdout)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(True, alpha=0.3)

    fpr_val, tpr_val, _ = roc_curve(y_val, y_val_prob)
    fpr_test, tpr_test, _ = roc_curve(y_test, y_test_prob)
    axes[1].plot(fpr_val, tpr_val, label=f"Validation (ROC-AUC={selected['roc_auc']:.4f})", color="#4C78A8", lw=2)
    axes[1].plot(fpr_test, tpr_test, label=f"Holdout Test (ROC-AUC={holdout_metrics['roc_auc']:.4f})", color="#E45756", lw=2)
    axes[1].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[1].set_title("ROC Curve (Validation vs. Holdout)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    pr_roc_path = figures_dir / "eval_01_pr_roc_curves.png"
    fig.savefig(pr_roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(pr_roc_path))

    # 2. Validation threshold trade-off curve
    p_v, r_v, t_v = precision_recall_curve(y_val, y_val_prob)
    p_v, r_v = p_v[:-1], r_v[:-1]
    denom = p_v + r_v
    f1_v = np.where(denom > 0.0, (2.0 * p_v * r_v) / denom, 0.0)
    # Downsample curve points evenly for crisp rendering
    step = max(1, len(t_v) // 1000)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(t_v[::step], p_v[::step], label="Precision", color="#4C78A8", lw=1.8)
    ax.plot(t_v[::step], r_v[::step], label="Recall", color="#F58518", lw=1.8)
    ax.plot(t_v[::step], f1_v[::step], label="F1-score", color="#2CA02C", lw=2.0)
    for name, label, ls in [
        ("max_f1", f"Selected Max-F1 (t={selected['threshold']:.3f})", "--"),
        ("high_precision", f"High-Precision (t={operating_points['high_precision']['threshold']:.3f})", ":"),
        ("high_recall", f"High-Recall (t={operating_points['high_recall']['threshold']:.3f})", "-."),
    ]:
        t_val = operating_points[name]["threshold"]
        ax.axvline(t_val, linestyle=ls, lw=1.5, label=label)
    ax.set_title("Validation Precision, Recall & F1 vs. Decision Threshold")
    ax.set_xlabel("Decision Threshold (on Uncalibrated Model Scores)")
    ax.set_ylabel("Metric Value")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    tradeoff_path = figures_dir / "eval_02_threshold_tradeoff.png"
    fig.savefig(tradeoff_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(tradeoff_path))

    # 3. Holdout confusion matrix at frozen threshold
    cm = np.array(
        [
            [holdout_metrics["tn"], holdout_metrics["fp"]],
            [holdout_metrics["fn"], holdout_metrics["tp"]],
        ]
    )
    cm_pct = cm / cm.sum() * 100.0
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Legit (0)", "Predicted Fraud (1)"])
    ax.set_yticklabels(["Actual Legit (0)", "Actual Fraud (1)"])
    ax.set_title(
        f"Holdout Test Confusion Matrix (Frozen t = {holdout_metrics['threshold']:.4f})"
    )
    thresh_color = cm.max() * 0.5
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh_color else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({cm_pct[i, j]:.2f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    cm_path = figures_dir / "eval_03_holdout_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(cm_path))

    # 4. Top 15 features by Mean |TreeSHAP| & Gain Importance (Validation sample)
    plot_imp = importance_df.iloc[::-1]
    y_pos = np.arange(len(plot_imp))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].barh(y_pos, plot_imp["mean_abs_treeshap"], color="#4C78A8")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_imp["feature"])
    axes[0].set_xlabel("Mean |TreeSHAP| (log-odds margin)")
    axes[0].set_title("Top 15 Features by Mean |TreeSHAP| (Validation Sample)")
    axes[0].grid(True, axis="x", alpha=0.3)

    axes[1].barh(y_pos, plot_imp["gain_importance"], color="#F58518")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(plot_imp["feature"])
    axes[1].set_xlabel("Total Split Gain")
    axes[1].set_title("LightGBM Gain Importance (Same Top 15 Features)")
    axes[1].grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    imp_path = figures_dir / "eval_04_feature_importance_treeshap.png"
    fig.savefig(imp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(imp_path))

    return saved_paths


def run_stage6_evaluation(
    model_path: Path = MODELS_DIR / "stage5_lightgbm_no_rel_day.joblib",
    final_model_path: Path = MODELS_DIR / "final_fraud_model.joblib",
    evaluation_dir: Path = EVALUATION_DIR,
    figures_dir: Path = FIGURES_DIR,
    data_dir: Path | str | None = None,
    shap_sample_size: int = 5000,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run Stage 6 threshold selection, TreeSHAP interpretability, and single final holdout evaluation."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Frozen Stage 5 model bundle not found: {model_path}")

    bundle = joblib.load(model_path)

    # Reconstruct exact Stage 3 chronological splits deterministically
    merged_df, _ = load_merged_train_data(data_dir=data_dir, validate=True)
    train_df, val_df, test_df = chronological_train_val_test_split(merged_df)
    split_summary = summarize_splits(train_df, val_df, test_df)
    del merged_df, train_df
    gc.collect()

    # 1. Validation-only threshold selection (holdout test_df untouched)
    val_feat = engineer_features(val_df)
    y_val = val_feat["isFraud"].to_numpy(dtype=np.int64)
    X_val_raw = prepare_model_inputs(
        val_feat, bundle["numeric_cols"], bundle["categorical_cols"]
    )
    del val_df, val_feat
    gc.collect()

    X_val_transformed = bundle["preprocessor"].transform(X_val_raw)
    del X_val_raw
    gc.collect()

    y_val_prob = bundle["model"].predict_proba(X_val_transformed)[:, 1]
    val_threshold_analysis = select_validation_operating_points(y_val, y_val_prob)
    selected_threshold = val_threshold_analysis["selected_operating_point"]["threshold"]

    # 2. Interpretability on fixed reproducible validation sample
    rng = np.random.default_rng(random_state)
    n_sample = min(shap_sample_size, X_val_transformed.shape[0])
    sample_idx = np.sort(rng.choice(X_val_transformed.shape[0], size=n_sample, replace=False))
    feature_names = list(bundle["numeric_cols"]) + list(bundle["categorical_cols"])
    importance_df = compute_treeshap_and_gain_importance(
        bundle["model"], X_val_transformed[sample_idx], feature_names=feature_names, top_n=15
    )
    del X_val_transformed
    gc.collect()

    # 3. Single final evaluation on frozen holdout test_df using frozen model & frozen threshold
    y_test = test_df["isFraud"].to_numpy(dtype=np.int64)
    y_test_prob, holdout_metrics = score_bundle_on_split(
        bundle, test_df, threshold=selected_threshold
    )
    holdout_default_metrics = _evaluate_with_alert_rate(y_test, y_test_prob, threshold=0.50)
    del test_df
    gc.collect()

    # 4. Save evaluation plots & artifacts
    plot_paths = _save_evaluation_plots(
        y_val=y_val,
        y_val_prob=y_val_prob,
        y_test=y_test,
        y_test_prob=y_test_prob,
        operating_points=val_threshold_analysis["operating_points"],
        holdout_metrics=holdout_metrics,
        importance_df=importance_df,
        figures_dir=figures_dir,
    )

    feature_engineering_config = {
        "use_rel_day": "rel_day" in bundle["numeric_cols"],
        "missing_indicator_cols": list(DEFAULT_MISSING_INDICATOR_COLS),
    }
    evaluation_payload = {
        "model_source": model_path.name,
        "random_seed": random_state,
        "probability_note": (
            "Model trained with scale_pos_weight; predicted scores are uncalibrated "
            "ranking scores. Threshold selection optimizes decision cutoffs and does "
            "not calibrate probabilities."
        ),
        "pr_auc_definition": "sklearn.metrics.average_precision_score (Average Precision, AP)",
        "split_summary": split_summary.reset_index().to_dict(orient="records"),
        "feature_engineering_config": feature_engineering_config,
        "validation_threshold_selection": val_threshold_analysis,
        "holdout_test_evaluation": {
            "frozen_selected_threshold": holdout_metrics,
            "provisional_0_50_reference": holdout_default_metrics,
        },
        "interpretability": {
            "method": "LightGBM built-in gain importance and TreeSHAP (pred_contrib=True)",
            "validation_sample_size": int(n_sample),
            "note": "Feature attributions reflect model contribution, not causal effects.",
            "top_15_features": importance_df.to_dict(orient="records"),
        },
        "saved_plots": [Path(p).name for p in plot_paths],
    }

    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    final_bundle = {
        "model": bundle["model"],
        "preprocessor": bundle["preprocessor"],
        "numeric_cols": bundle["numeric_cols"],
        "categorical_cols": bundle["categorical_cols"],
        "feature_engineering_config": feature_engineering_config,
        "threshold": selected_threshold,
        "metadata": {
            **bundle.get("metadata", {}),
            "selected_threshold": selected_threshold,
            "selection_criterion": "validation_max_f1",
            "validation_metrics": val_threshold_analysis["selected_operating_point"],
            "holdout_metrics": holdout_metrics,
            "probability_note": evaluation_payload["probability_note"],
        },
    }
    joblib.dump(final_bundle, final_model_path, compress=3)

    evaluation_dir.mkdir(parents=True, exist_ok=True)
    json_path = evaluation_dir / "stage6_final_evaluation.json"
    json_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")

    return evaluation_payload


if __name__ == "__main__":
    report = run_stage6_evaluation()
    print("=== VALIDATION OPERATING POINTS ===")
    val_ops = pd.DataFrame(report["validation_threshold_selection"]["operating_points"]).T
    print(val_ops.to_string())
    print("\n=== FINAL HOLDOUT TEST EVALUATION (FROZEN MODEL & THRESHOLD) ===")
    print(pd.DataFrame([report["holdout_test_evaluation"]["frozen_selected_threshold"]]).to_string(index=False))
    print("\n=== TOP 15 FEATURES (VALIDATION TREESHAP & GAIN) ===")
    print(pd.DataFrame(report["interpretability"]["top_15_features"]).to_string(index=False))
