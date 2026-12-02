"""Stage 6.1 behavioral feature engineering ablation experiments (E0-E4)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.data.load import load_merged_train_data
from src.data.split import chronological_train_val_test_split
from src.features.behavioral import build_behavioral_features
from src.features.build_features import engineer_features
from src.features.preprocess import build_preprocessor, prepare_model_inputs, select_feature_columns
from src.models.evaluate import select_validation_operating_points
from src.models.metrics import evaluate_binary_classifier
from src.models.train import (
    build_lightgbm_model,
    compute_scale_pos_weight,
    train_and_evaluate_model,
)
from src.utils.config import EVALUATION_DIR, FIGURES_DIR, MODELS_DIR, RANDOM_SEED


def compute_recall_precision_targets(
    y_val: Any,
    y_val_prob: Any,
    recall_target: float = 0.80,
    precision_target: float = 0.50,
) -> dict[str, Any]:
    """Compute precision at >=80% recall, recall at >=50% precision, and joint feasibility."""
    y_true_arr = np.asarray(y_val, dtype=np.int64)
    y_prob_arr = np.asarray(y_val_prob, dtype=np.float64)

    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
    p = precisions[:-1]
    r = recalls[:-1]
    n_rows = len(y_true_arr)

    # Best precision achievable while maintaining recall >= recall_target
    r_mask = r >= recall_target
    if np.any(r_mask):
        r_candidates = np.where(r_mask)[0]
        idx_r80 = int(r_candidates[np.argmax(p[r_candidates])])
        t_r80 = float(thresholds[idx_r80])
        m_r80 = evaluate_binary_classifier(y_true_arr, y_prob_arr, threshold=t_r80)
        p_at_r80 = m_r80["precision"]
        alert_r80 = round((m_r80["tp"] + m_r80["fp"]) / n_rows * 100.0, 4)
    else:
        t_r80, p_at_r80, alert_r80 = 0.0, 0.0, 100.0

    # Best recall achievable while maintaining precision >= precision_target
    p_mask = p >= precision_target
    if np.any(p_mask):
        p_candidates = np.where(p_mask)[0]
        idx_p50 = int(p_candidates[np.argmax(r[p_candidates])])
        t_p50 = float(thresholds[idx_p50])
        m_p50 = evaluate_binary_classifier(y_true_arr, y_prob_arr, threshold=t_p50)
        r_at_p50 = m_p50["recall"]
        alert_p50 = round((m_p50["tp"] + m_p50["fp"]) / n_rows * 100.0, 4)
    else:
        t_p50, r_at_p50, alert_p50 = 1.0, 0.0, 0.0

    joint_mask = (r >= recall_target) & (p >= precision_target)
    meets_both = bool(np.any(joint_mask))

    return {
        "precision_at_80_recall": p_at_r80,
        "threshold_at_80_recall": round(t_r80, 6),
        "alert_rate_at_80_recall_pct": alert_r80,
        "recall_at_50_precision": r_at_p50,
        "threshold_at_50_precision": round(t_p50, 6),
        "alert_rate_at_50_precision_pct": alert_p50,
        "meets_80_recall_and_50_precision": meets_both,
    }


def _summarize_experiment(
    name: str,
    description: str,
    num_features: int,
    added_features: int,
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    train_time_sec: float,
    predict_time_sec: float,
) -> dict[str, Any]:
    op = select_validation_operating_points(y_val, y_val_prob)["selected_operating_point"]
    targets = compute_recall_precision_targets(y_val, y_val_prob)
    return {
        "experiment": name,
        "description": description,
        "num_features": int(num_features),
        "added_behavioral_features": int(added_features),
        "ap": op["pr_auc"],
        "roc_auc": op["roc_auc"],
        "max_f1_threshold": round(float(op["threshold"]), 6),
        "precision": op["precision"],
        "recall": op["recall"],
        "f1": op["f1"],
        "fp": op["fp"],
        "fn": op["fn"],
        "tp": op["tp"],
        "tn": op["tn"],
        "alert_rate_pct": op["alert_rate_pct"],
        **targets,
        "train_time_sec": round(train_time_sec, 3),
        "predict_time_sec": round(predict_time_sec, 3),
    }


def _save_ablation_plot(
    y_val: np.ndarray,
    prob_curves: dict[str, tuple[np.ndarray, float]],
    figures_dir: Path,
) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = ["#4C78A8", "#72B7B2", "#F58518", "#54A24B", "#E45756"]

    for color, (label, (probs, ap_val)) in zip(colors, prob_curves.items()):
        p, r, _ = precision_recall_curve(y_val, probs)
        ax.plot(r, p, label=f"{label} (AP={ap_val:.4f})", color=color, lw=2.0)

    ax.axvline(0.80, color="gray", linestyle="--", lw=1.2, label="Target Recall = 0.80")
    ax.axhline(0.50, color="black", linestyle=":", lw=1.2, label="Target Precision = 0.50")
    ax.scatter([0.80], [0.50], color="red", marker="*", s=140, zorder=6, label="Target (R=0.80, P=0.50)")
    ax.set_title("Stage 6.1 Validation Precision-Recall Curves (E0-E4)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = figures_dir / "eval_6_1_ablation_pr_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_stage6_1_ablation(
    baseline_bundle_path: Path = MODELS_DIR / "stage5_lightgbm_no_rel_day.joblib",
    evaluation_dir: Path = EVALUATION_DIR,
    figures_dir: Path = FIGURES_DIR,
    data_dir: Path | str | None = None,
    missing_threshold: float = 0.90,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run E0-E4 behavioral feature ablation strictly on chronological train/val."""
    if not baseline_bundle_path.is_file():
        raise FileNotFoundError(f"Baseline model bundle not found: {baseline_bundle_path}")

    merged_df, _ = load_merged_train_data(data_dir=data_dir, validate=True)
    train_df, val_df, test_df = chronological_train_val_test_split(merged_df)
    # Holdout test data is excluded completely from Stage 6.1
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
    import time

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

    # Precompute E4 once (superset of E1, E2, E3, E4 columns) to keep memory and runtime lean
    train_beh_all, val_beh_all = build_behavioral_features(train_base, val_base, tier="E4")
    all_beh_cols = list(train_beh_all.columns)

    train_base_inputs = prepare_model_inputs(train_base, base_num_cols, base_cat_cols)
    val_base_inputs = prepare_model_inputs(val_base, base_num_cols, base_cat_cols)
    del train_base, val_base
    gc.collect()

    tiers = [
        ("E1", "E1: Frequency & velocity (5 features)", all_beh_cols[:5]),
        ("E2", "E2: E1 + spending stats (10 features)", all_beh_cols[:10]),
        ("E3", "E3: E2 + card/addr/email links (15 features)", all_beh_cols[:15]),
        ("E4", "E4: E3 + chronological fraud rates (21 features)", all_beh_cols[:21]),
    ]

    for tier_name, desc, tier_cols in tiers:
        num_cols = base_num_cols + tier_cols
        X_tr_raw = pd.concat(
            [train_base_inputs, train_beh_all[tier_cols].astype(np.float32)], axis=1
        )
        X_va_raw = pd.concat(
            [val_base_inputs, val_beh_all[tier_cols].astype(np.float32)], axis=1
        )

        prep = build_preprocessor(num_cols, base_cat_cols, model_type="tree")
        X_tr = prep.fit_transform(X_tr_raw)
        X_va = prep.transform(X_va_raw)
        del X_tr_raw, X_va_raw
        gc.collect()

        model = build_lightgbm_model(scale_pos_weight=scale_pos_weight, random_state=random_state)
        _, y_va_prob, metrics = train_and_evaluate_model(model, X_tr, y_train, X_va, y_val)

        rec = _summarize_experiment(
            name=tier_name,
            description=desc,
            num_features=len(num_cols) + len(base_cat_cols),
            added_features=len(tier_cols),
            y_val=y_val,
            y_val_prob=y_va_prob,
            train_time_sec=metrics["train_time_sec"],
            predict_time_sec=metrics["predict_time_sec"],
        )
        results.append(rec)
        prob_curves[tier_name] = (y_va_prob, rec["ap"])
        del prep, X_tr, X_va, model
        gc.collect()

    plot_path = _save_ablation_plot(y_val, prob_curves, figures_dir)

    evaluation_dir.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(evaluation_dir / "stage6_1_ablation.csv", index=False)

    payload = {
        "experiment": "Stage 6.1 Behavioral Feature Engineering Ablation (E0-E4)",
        "random_seed": random_state,
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "val_fraud_count": int(y_val.sum()),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "target_goal": {"recall": 0.80, "precision": 0.50},
        "holdout_accessed": False,
        "plot_file": plot_path.name,
        "results": results,
    }
    (evaluation_dir / "stage6_1_ablation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    summary = run_stage6_1_ablation()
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
