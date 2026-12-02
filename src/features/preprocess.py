"""Leak-free, model-aware preprocessing utilities fitted on training data only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

DEFAULT_EXCLUDE_COLS: tuple[str, ...] = ("TransactionID", "isFraud", "TransactionDT")


def cast_to_float32(values: Any) -> Any:
    """Cast dense arrays or sparse matrices to float32 to reduce memory usage."""
    return values.astype(np.float32)


def select_feature_columns(
    train_df: pd.DataFrame,
    missing_threshold: float = 0.90,
    exclude_cols: tuple[str, ...] = DEFAULT_EXCLUDE_COLS,
) -> dict[str, list[str]]:
    """Select numeric and categorical features using training-split missingness only.

    Columns with missing fraction strictly greater than ``missing_threshold`` in
    ``train_df`` are dropped. ``exclude_cols`` (IDs, target, raw timestamp) are
    never included in the returned feature lists.
    """
    if not 0.0 <= missing_threshold <= 1.0:
        raise ValueError(f"missing_threshold must be between 0.0 and 1.0, got {missing_threshold}.")

    excluded_present = [col for col in exclude_cols if col in train_df.columns]
    candidate_cols = [col for col in train_df.columns if col not in exclude_cols]

    dropped_high_missing_cols: list[str] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in candidate_cols:
        missing_frac = float(train_df[col].isna().mean())
        if missing_frac > missing_threshold:
            dropped_high_missing_cols.append(col)
            continue
        if pd.api.types.is_numeric_dtype(train_df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "dropped_high_missing_cols": dropped_high_missing_cols,
        "excluded_cols": excluded_present,
    }


def prepare_model_inputs(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Slice selected feature columns and normalize string nulls for sklearn."""
    selected_cols = numeric_cols + categorical_cols
    missing_cols = [col for col in selected_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing expected feature columns: {missing_cols[:5]}")

    data: dict[str, pd.Series | np.ndarray] = {}
    for col in numeric_cols:
        data[col] = df[col].astype(np.float32)
    for col in categorical_cols:
        # Convert pandas StringDtype / pd.NA cleanly to object/np.nan for SimpleImputer
        series = df[col]
        if not pd.api.types.is_object_dtype(series):
            series = series.astype("object")
        data[col] = series.where(series.notna(), np.nan)

    return pd.DataFrame(data, index=df.index)


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    model_type: str = "tree",
) -> ColumnTransformer:
    """Build an unfitted sklearn ColumnTransformer for linear or tree models.

    - ``"linear"``: median imputation + StandardScaler (float32) for numeric;
      ``"<MISSING>"`` constant imputation + OneHotEncoder (sparse float32) for categoricals.
    - ``"tree"``: median imputation (float32) for numeric;
      ``"<MISSING>"`` constant imputation + OrdinalEncoder (unknown -> -1, float32) for categoricals.
      Note: ``OrdinalEncoder`` assigns artificial integer codes to nominal categories
      and is used strictly as a practical, low-memory tree-model baseline rather than
      assuming an inherent category ordering.
    """
    if model_type not in {"linear", "tree"}:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'linear' or 'tree'.")

    if model_type == "linear":
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("float32", FunctionTransformer(cast_to_float32, feature_names_out="one-to-one")),
            ]
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="<MISSING>")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
        sparse_threshold = 1.0
    else:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("float32", FunctionTransformer(cast_to_float32, feature_names_out="one-to-one")),
            ]
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="<MISSING>")),
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
        sparse_threshold = 0.0

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))
    if not transformers:
        raise ValueError("At least one numeric or categorical column must be provided.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=sparse_threshold,
    )


def count_matrix_nans(matrix: Any) -> int:
    """Count NaN values in either a dense NumPy array or a SciPy sparse matrix."""
    if sparse.issparse(matrix):
        return int(np.isnan(matrix.data).sum())
    return int(np.isnan(matrix).sum())


def matrix_memory_mb(matrix: Any) -> float:
    """Measure approximate in-memory footprint (MB) of a dense or sparse matrix."""
    if sparse.issparse(matrix):
        total_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    else:
        total_bytes = int(np.asarray(matrix).nbytes)
    return round(total_bytes / (1024.0 ** 2), 2)
