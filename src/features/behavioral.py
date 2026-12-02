"""Strictly chronological, leakage-safe behavioral feature engineering (Stage 6.1).

All historical aggregations operate strictly on transactions with
``TransactionDT < current_TransactionDT`` by grouping identical timestamps into
atomic read-then-update batches. Unsupervised features (E1-E3) never read
``isFraud``. Supervised historical fraud-rate features (E4) read ``isFraud``
only from strictly earlier training timestamps during training, and use the
frozen end-of-training statistics when transforming validation or inference rows.
"""

from __future__ import annotations

from collections import defaultdict, deque
import math
from typing import Any

import numpy as np
import pandas as pd

SECONDS_1H: int = 3600
SECONDS_24H: int = 86400

E1_FEATURES: tuple[str, ...] = (
    "card1_prior_tx_count",
    "card1_addr1_prior_tx_count",
    "card1_time_since_last_tx",
    "card1_prior_tx_1h",
    "card1_prior_tx_24h",
)

E2_FEATURES: tuple[str, ...] = (
    "card1_prior_amt_mean",
    "card1_prior_amt_std",
    "amt_diff_card1_prior_mean",
    "amt_ratio_card1_prior_mean",
    "amt_zscore_card1_prior",
)

E3_FEATURES: tuple[str, ...] = (
    "card1_prior_unique_addr1",
    "card1_prior_unique_email",
    "is_new_card1_addr1",
    "is_new_card1_email",
    "card1_addr1_prior_share",
)

TARGET_RATE_COLS: tuple[str, ...] = (
    "card1",
    "card2",
    "ProductCD",
    "P_emaildomain",
    "R_emaildomain",
    "addr1",
)

E4_FEATURES: tuple[str, ...] = tuple(f"{col}_prior_fraud_rate" for col in TARGET_RATE_COLS)

E5_KEY_SPECS: dict[str, tuple[str, ...]] = {
    f"{col}_prior_fraud_rate": (col,) for col in TARGET_RATE_COLS
}

E6_KEY_SPECS: dict[str, tuple[str, ...]] = {
    "card1_addr1_prior_fraud_rate": ("card1", "addr1"),
    "card1_P_emaildomain_prior_fraud_rate": ("card1", "P_emaildomain"),
    "card1_addr1_P_emaildomain_prior_fraud_rate": ("card1", "addr1", "P_emaildomain"),
}

E7_KEY_SPECS: dict[str, tuple[str, ...]] = {
    **E5_KEY_SPECS,
    **E6_KEY_SPECS,
}

VALID_TIERS: tuple[str, ...] = ("E1", "E2", "E3", "E4")


def _normalize_key(val: Any) -> Any:
    """Return None if missing/NaN, else a hashable normalized scalar."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (np.floating, float)):
        if math.isnan(float(val)):
            return None
        # Normalize integral floats (e.g. addr1=315.0) consistently
        if float(val).is_integer():
            return int(val)
        return float(val)
    if isinstance(val, np.integer):
        return int(val)
    return val


def _sorted_timestamp_batches(dt_arr: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Return original row indices grouped by ascending unique TransactionDT."""
    order = np.argsort(dt_arr, kind="mergesort")
    sorted_dt = dt_arr[order]
    unique_dts, first_idx = np.unique(sorted_dt, return_index=True)
    batches: list[tuple[int, np.ndarray]] = []
    for idx, t in enumerate(unique_dts):
        start = int(first_idx[idx])
        end = int(first_idx[idx + 1]) if idx + 1 < len(first_idx) else len(order)
        batches.append((int(t), order[start:end]))
    return batches


class CausalBehaviorTracker:
    """Online state for E1-E3 unsupervised historical behavioral features."""

    def __init__(self) -> None:
        self.card_count: dict[Any, int] = defaultdict(int)
        self.card_addr_count: dict[tuple[Any, Any], int] = defaultdict(int)
        self.card_last_dt: dict[Any, int] = {}
        self.card_ts_1h: dict[Any, deque[int]] = defaultdict(deque)
        self.card_ts_24h: dict[Any, deque[int]] = defaultdict(deque)

        # Welford online statistics for TransactionAmt per card1
        self.card_amt_n: dict[Any, int] = defaultdict(int)
        self.card_amt_mean: dict[Any, float] = defaultdict(float)
        self.card_amt_m2: dict[Any, float] = defaultdict(float)

        # Historical card1 -> addr1 / P_emaildomain sets
        self.card_addrs: dict[Any, set[Any]] = defaultdict(set)
        self.card_emails: dict[Any, set[Any]] = defaultdict(set)

    def transform_and_update(
        self,
        df: pd.DataFrame,
        include_e2: bool = True,
        include_e3: bool = True,
    ) -> pd.DataFrame:
        """Compute strictly causal E1 (and optionally E2, E3) features in batch order.

        Rows sharing the same ``TransactionDT`` are read before any state updates
        occur for that timestamp, guaranteeing zero same-second or future leakage.
        Output rows preserve the exact index and row order of ``df``.
        """
        required = ("TransactionDT", "TransactionAmt", "card1", "addr1", "P_emaildomain")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(f"Missing required columns for behavioral features: {missing}")
        if df["TransactionDT"].isna().any():
            raise ValueError("TransactionDT contains null values.")

        n = len(df)
        dt_arr = df["TransactionDT"].to_numpy(dtype=np.int64)
        amt_arr = df["TransactionAmt"].to_numpy(dtype=np.float64)
        card1_vals = df["card1"].tolist()
        addr1_vals = df["addr1"].tolist()
        email_vals = df["P_emaildomain"].tolist()

        # Allocate outputs aligned to original row indices
        out_card_cnt = np.zeros(n, dtype=np.int32)
        out_card_addr_cnt = np.zeros(n, dtype=np.int32)
        out_dt_diff = np.full(n, np.nan, dtype=np.float32)
        out_1h = np.zeros(n, dtype=np.int32)
        out_24h = np.zeros(n, dtype=np.int32)

        if include_e2:
            out_amt_mean = np.full(n, np.nan, dtype=np.float32)
            out_amt_std = np.full(n, np.nan, dtype=np.float32)
            out_amt_diff = np.full(n, np.nan, dtype=np.float32)
            out_amt_ratio = np.full(n, np.nan, dtype=np.float32)
            out_amt_zscore = np.full(n, np.nan, dtype=np.float32)

        if include_e3:
            out_uniq_addr = np.zeros(n, dtype=np.int32)
            out_uniq_email = np.zeros(n, dtype=np.int32)
            out_new_addr = np.zeros(n, dtype=np.int8)
            out_new_email = np.zeros(n, dtype=np.int8)
            out_addr_share = np.full(n, np.nan, dtype=np.float32)

        for t, idx_batch in _sorted_timestamp_batches(dt_arr):
            cutoff_1h = t - SECONDS_1H
            cutoff_24h = t - SECONDS_24H

            # 1. READ PHASE: read state before updating with any row at timestamp t
            for row_idx in idx_batch:
                i = int(row_idx)
                card = _normalize_key(card1_vals[i])
                if card is None:
                    continue

                addr = _normalize_key(addr1_vals[i])
                email = _normalize_key(email_vals[i])
                amt = float(amt_arr[i])

                prev_cnt = self.card_count[card]
                out_card_cnt[i] = prev_cnt

                if addr is not None:
                    prev_ca_cnt = self.card_addr_count[(card, addr)]
                    out_card_addr_cnt[i] = prev_ca_cnt
                else:
                    prev_ca_cnt = 0

                last_dt = self.card_last_dt.get(card)
                if last_dt is not None:
                    out_dt_diff[i] = float(t - last_dt)

                dq1 = self.card_ts_1h[card]
                while dq1 and dq1[0] < cutoff_1h:
                    dq1.popleft()
                out_1h[i] = len(dq1)

                dq24 = self.card_ts_24h[card]
                while dq24 and dq24[0] < cutoff_24h:
                    dq24.popleft()
                out_24h[i] = len(dq24)

                if include_e2:
                    n_amt = self.card_amt_n[card]
                    if n_amt >= 1:
                        mean_val = self.card_amt_mean[card]
                        out_amt_mean[i] = mean_val
                        if not math.isnan(amt):
                            out_amt_diff[i] = amt - mean_val
                            out_amt_ratio[i] = amt / (mean_val + 1e-3)
                        if n_amt >= 2:
                            var_val = max(self.card_amt_m2[card] / (n_amt - 1), 0.0)
                            std_val = math.sqrt(var_val)
                            out_amt_std[i] = std_val
                            if not math.isnan(amt):
                                out_amt_zscore[i] = (amt - mean_val) / max(std_val, 1.0)

                if include_e3:
                    seen_addrs = self.card_addrs[card]
                    seen_emails = self.card_emails[card]
                    out_uniq_addr[i] = len(seen_addrs)
                    out_uniq_email[i] = len(seen_emails)
                    if prev_cnt > 0:
                        if addr is not None and addr not in seen_addrs:
                            out_new_addr[i] = 1
                        if email is not None and email not in seen_emails:
                            out_new_email[i] = 1
                        if addr is not None:
                            out_addr_share[i] = prev_ca_cnt / float(prev_cnt)

            # 2. UPDATE PHASE: commit timestamp t rows after all reads at t finish
            for row_idx in idx_batch:
                i = int(row_idx)
                card = _normalize_key(card1_vals[i])
                if card is None:
                    continue

                addr = _normalize_key(addr1_vals[i])
                email = _normalize_key(email_vals[i])
                amt = float(amt_arr[i])

                self.card_count[card] += 1
                self.card_last_dt[card] = t
                self.card_ts_1h[card].append(t)
                self.card_ts_24h[card].append(t)

                if addr is not None:
                    self.card_addr_count[(card, addr)] += 1
                    self.card_addrs[card].add(addr)
                if email is not None:
                    self.card_emails[card].add(email)

                if include_e2 and not math.isnan(amt):
                    n_amt = self.card_amt_n[card] + 1
                    self.card_amt_n[card] = n_amt
                    delta = amt - self.card_amt_mean[card]
                    new_mean = self.card_amt_mean[card] + delta / n_amt
                    delta2 = amt - new_mean
                    self.card_amt_mean[card] = new_mean
                    self.card_amt_m2[card] += delta * delta2

        cols: dict[str, np.ndarray] = {
            "card1_prior_tx_count": out_card_cnt,
            "card1_addr1_prior_tx_count": out_card_addr_cnt,
            "card1_time_since_last_tx": out_dt_diff,
            "card1_prior_tx_1h": out_1h,
            "card1_prior_tx_24h": out_24h,
        }
        if include_e2:
            cols.update(
                {
                    "card1_prior_amt_mean": out_amt_mean,
                    "card1_prior_amt_std": out_amt_std,
                    "amt_diff_card1_prior_mean": out_amt_diff,
                    "amt_ratio_card1_prior_mean": out_amt_ratio,
                    "amt_zscore_card1_prior": out_amt_zscore,
                }
            )
        if include_e3:
            cols.update(
                {
                    "card1_prior_unique_addr1": out_uniq_addr,
                    "card1_prior_unique_email": out_uniq_email,
                    "is_new_card1_addr1": out_new_addr,
                    "is_new_card1_email": out_new_email,
                    "card1_addr1_prior_share": out_addr_share,
                }
            )
        return pd.DataFrame(cols, index=df.index)


class ChronologicalTargetEncoder:
    """Strictly chronological smoothed fraud-rate encoder (E4, E5, E6).

    Supports both single-column keys (e.g. ``card1``) and composite keys
    (e.g. ``("card1", "addr1", "P_emaildomain")``). Training rows receive
    smoothed historical fraud rates computed exclusively from training rows with
    ``TransactionDT < current_TransactionDT``. Validation/inference rows use the
    frozen end-of-training statistics and never read or update target labels.
    """

    def __init__(
        self,
        cols: tuple[str, ...] = TARGET_RATE_COLS,
        smoothing: float = 20.0,
        key_specs: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        if smoothing <= 0.0:
            raise ValueError(f"smoothing must be positive, got {smoothing}.")
        self.key_specs: dict[str, tuple[str, ...]] = (
            dict(key_specs)
            if key_specs is not None
            else {f"{col}_prior_fraud_rate": (col,) for col in cols}
        )
        if not self.key_specs:
            raise ValueError("key_specs must not be empty.")
        self.cols = tuple(
            dict.fromkeys(src for group_cols in self.key_specs.values() for src in group_cols)
        )
        self.smoothing = float(smoothing)
        self.global_count: int = 0
        self.global_fraud_sum: float = 0.0
        self.counts: dict[str, dict[Any, int]] = {
            out_name: defaultdict(int) for out_name in self.key_specs
        }
        self.fraud_sums: dict[str, dict[Any, float]] = {
            out_name: defaultdict(float) for out_name in self.key_specs
        }
        self.is_fitted: bool = False

    @staticmethod
    def _row_key(col_values: dict[str, list[Any]], group_cols: tuple[str, ...], row_idx: int) -> Any:
        if len(group_cols) == 1:
            norm = _normalize_key(col_values[group_cols[0]][row_idx])
            return "<MISSING>" if norm is None else norm
        parts = []
        for col in group_cols:
            norm = _normalize_key(col_values[col][row_idx])
            parts.append("<MISSING>" if norm is None else norm)
        return tuple(parts)

    def fit_transform_train(
        self,
        train_df: pd.DataFrame,
        target_col: str = "isFraud",
    ) -> pd.DataFrame:
        """Fit chronologically on ``train_df`` and return strictly causal rate features."""
        for col in ("TransactionDT", target_col, *self.cols):
            if col not in train_df.columns:
                raise KeyError(f"Missing required column for target encoding: '{col}'")
        if train_df["TransactionDT"].isna().any():
            raise ValueError("TransactionDT contains null values.")

        n = len(train_df)
        dt_arr = train_df["TransactionDT"].to_numpy(dtype=np.int64)
        y_arr = train_df[target_col].to_numpy(dtype=np.float64)
        col_values = {col: train_df[col].tolist() for col in self.cols}

        outputs = {
            out_name: np.full(n, np.nan, dtype=np.float32) for out_name in self.key_specs
        }

        self.global_count = 0
        self.global_fraud_sum = 0.0
        self.counts = {out_name: defaultdict(int) for out_name in self.key_specs}
        self.fraud_sums = {out_name: defaultdict(float) for out_name in self.key_specs}

        for _, idx_batch in _sorted_timestamp_batches(dt_arr):
            prior_global_rate = (
                self.global_fraud_sum / self.global_count
                if self.global_count > 0
                else np.nan
            )

            # 1. READ PHASE: use strictly < current TransactionDT labels only
            if not math.isnan(prior_global_rate):
                for out_name, group_cols in self.key_specs.items():
                    out_col = outputs[out_name]
                    c_map = self.counts[out_name]
                    f_map = self.fraud_sums[out_name]
                    for row_idx in idx_batch:
                        i = int(row_idx)
                        key = self._row_key(col_values, group_cols, i)
                        c = c_map.get(key, 0)
                        f_sum = f_map.get(key, 0.0)
                        out_col[i] = (f_sum + self.smoothing * prior_global_rate) / (
                            c + self.smoothing
                        )

            # 2. UPDATE PHASE: incorporate batch labels after reading
            for row_idx in idx_batch:
                i = int(row_idx)
                y_val = float(y_arr[i])
                self.global_count += 1
                self.global_fraud_sum += y_val
                for out_name, group_cols in self.key_specs.items():
                    key = self._row_key(col_values, group_cols, i)
                    self.counts[out_name][key] += 1
                    self.fraud_sums[out_name][key] += y_val

        self.is_fitted = True
        return pd.DataFrame(outputs, index=train_df.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode rows using frozen end-of-training label statistics only."""
        if not self.is_fitted:
            raise RuntimeError("ChronologicalTargetEncoder must be fitted on training data first.")
        if self.global_count == 0:
            raise RuntimeError("Training encoder has zero observed training rows.")

        missing = [col for col in self.cols if col not in df.columns]
        if missing:
            raise KeyError(f"Missing required columns for target encoding transform: {missing}")

        global_rate = self.global_fraud_sum / self.global_count
        n = len(df)
        col_values = {col: df[col].tolist() for col in self.cols}
        outputs: dict[str, np.ndarray] = {}

        for out_name, group_cols in self.key_specs.items():
            out_arr = np.empty(n, dtype=np.float32)
            c_map = self.counts[out_name]
            f_map = self.fraud_sums[out_name]
            for i in range(n):
                key = self._row_key(col_values, group_cols, i)
                c = c_map.get(key, 0)
                f_sum = f_map.get(key, 0.0)
                out_arr[i] = (f_sum + self.smoothing * global_rate) / (c + self.smoothing)
            outputs[out_name] = out_arr

        return pd.DataFrame(outputs, index=df.index)


def build_historical_fraud_rate_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    key_specs: dict[str, tuple[str, ...]],
    smoothing: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit chronological fraud-rate encodings on train and transform val without val labels."""
    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError("train_df and val_df must both be non-empty.")

    train_max_dt = int(train_df["TransactionDT"].max())
    val_min_dt = int(val_df["TransactionDT"].min())
    if not (train_max_dt < val_min_dt):
        raise ValueError(
            f"Chronological order violation: train max dt ({train_max_dt}) >= val min dt ({val_min_dt})."
        )

    encoder = ChronologicalTargetEncoder(smoothing=smoothing, key_specs=key_specs)
    train_rates = encoder.fit_transform_train(train_df, target_col="isFraud")
    # Pass only source identifier columns so validation labels are never accessed
    val_rates = encoder.transform(val_df[list(encoder.cols)])
    return train_rates, val_rates


def build_behavioral_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tier: str,
    smoothing: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate strictly causal behavioral features for train and validation splits.

    ``train_df`` must strictly precede ``val_df`` chronologically. Validation labels
    (``val_df['isFraud']``) are never accessed in any tier (E1-E4).
    """
    if tier not in VALID_TIERS:
        raise ValueError(f"Unsupported tier '{tier}'. Expected one of {VALID_TIERS}.")
    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError("train_df and val_df must both be non-empty.")

    train_max_dt = int(train_df["TransactionDT"].max())
    val_min_dt = int(val_df["TransactionDT"].min())
    if not (train_max_dt < val_min_dt):
        raise ValueError(
            f"Chronological order violation: train max dt ({train_max_dt}) >= val min dt ({val_min_dt})."
        )

    include_e2 = tier in {"E2", "E3", "E4"}
    include_e3 = tier in {"E3", "E4"}

    tracker = CausalBehaviorTracker()
    train_unsup = tracker.transform_and_update(
        train_df, include_e2=include_e2, include_e3=include_e3
    )
    val_unsup = tracker.transform_and_update(
        val_df, include_e2=include_e2, include_e3=include_e3
    )

    if tier == "E4":
        encoder = ChronologicalTargetEncoder(smoothing=smoothing)
        train_e4 = encoder.fit_transform_train(train_df, target_col="isFraud")
        # Never pass or read val_df['isFraud']
        val_feature_view = val_df[list(TARGET_RATE_COLS)]
        val_e4 = encoder.transform(val_feature_view)
        train_features = pd.concat([train_unsup, train_e4], axis=1)
        val_features = pd.concat([val_unsup, val_e4], axis=1)
    else:
        train_features = train_unsup
        val_features = val_unsup

    return train_features, val_features
