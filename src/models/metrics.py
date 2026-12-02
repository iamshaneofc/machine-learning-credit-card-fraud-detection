"""Binary classification evaluation metrics for imbalanced fraud detection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    recall_score,
)


def evaluate_binary_classifier(
    y_true: Any,
    y_prob: Any,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute ranking, thresholded, and confusion-matrix metrics.

    ``pr_auc`` is computed with ``sklearn.metrics.average_precision_score``
    (Average Precision / AP, step-wise precision-recall summary) as the primary
    comparison metric for imbalanced fraud detection, with ``roc_auc`` secondary.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}.")

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    if y_true_arr.shape != y_prob_arr.shape:
        raise ValueError(
            f"Shape mismatch between y_true {y_true_arr.shape} and y_prob {y_prob_arr.shape}."
        )
    if len(y_true_arr) == 0:
        raise ValueError("Cannot evaluate on empty arrays.")
    if np.isnan(y_prob_arr).any():
        raise ValueError("Predicted probabilities contain NaN values.")
    if (y_prob_arr < 0.0).any() or (y_prob_arr > 1.0).any():
        raise ValueError("Predicted probabilities must lie within [0.0, 1.0].")
    if len(np.unique(y_true_arr)) < 2:
        raise ValueError("y_true must contain both positive and negative classes.")

    y_pred = (y_prob_arr >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 6),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 6),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
