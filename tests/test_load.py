"""Unit tests for read-only dataset verification and independent CSV loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.load import (
    inspect_join_coverage,
    load_train_identity,
    load_train_transaction,
    read_csv_header,
    summarize_missing_values,
    verify_dataset_files,
)
from src.utils import config
from src.utils.config import DATASET_FILES, get_data_dir


def _write_csv(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_verify_dataset_files_success(tmp_path: Path) -> None:
    for filename in DATASET_FILES.values():
        _write_csv(tmp_path / filename, "col1,col2\n1,2\n")

    sizes = verify_dataset_files(tmp_path)
    assert set(sizes.keys()) == set(DATASET_FILES.values())
    assert all(size > 0 for size in sizes.values())


def test_verify_dataset_files_missing_and_empty(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        verify_dataset_files(missing_dir)

    _write_csv(tmp_path / "train_transaction.csv", "TransactionID,isFraud\n1,0\n")
    with pytest.raises(FileNotFoundError):
        verify_dataset_files(tmp_path, required_files=("train_transaction.csv", "train_identity.csv"))

    (tmp_path / "empty.csv").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        verify_dataset_files(tmp_path, required_files=("empty.csv",))


def test_read_csv_header_reads_only_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    _write_csv(csv_path, "TransactionID,TransactionDT,TransactionAmt\n100,86400,49.95\n")

    header = read_csv_header(csv_path)
    assert header == ["TransactionID", "TransactionDT", "TransactionAmt"]


def test_read_csv_header_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_csv_header(tmp_path / "missing.csv")

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no header"):
        read_csv_header(empty_file)


def test_independent_loaders_preserve_original_dtypes(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / DATASET_FILES["train_transaction"],
        "TransactionID,isFraud,TransactionDT,TransactionAmt,ProductCD\n"
        "2987000,0,86400,68.5,W\n"
        "2987001,1,86401,29.0,W\n",
    )
    _write_csv(
        tmp_path / DATASET_FILES["train_identity"],
        "TransactionID,id_01,DeviceType\n"
        "2987000,-5.0,desktop\n",
    )

    tx_df = load_train_transaction(data_dir=tmp_path)
    id_df = load_train_identity(data_dir=tmp_path)

    assert len(tx_df) == 2
    assert len(id_df) == 1
    assert tx_df["TransactionID"].dtype == "int64"
    assert tx_df["TransactionDT"].dtype == "int64"
    assert tx_df["TransactionAmt"].dtype == "float64"
    assert "id_01" not in tx_df.columns
    assert "isFraud" not in id_df.columns


def test_inspect_join_coverage_metrics() -> None:
    tx_df = pd.DataFrame({"TransactionID": [1, 2, 3, 4], "isFraud": [0, 0, 1, 0]})
    id_df = pd.DataFrame({"TransactionID": [2, 4, 99], "DeviceType": ["mobile", "desktop", "mobile"]})

    coverage = inspect_join_coverage(tx_df, id_df)
    assert coverage["transaction_rows"] == 4
    assert coverage["transaction_key_is_unique"] is True
    assert coverage["identity_rows"] == 3
    assert coverage["identity_key_is_unique"] is True
    assert coverage["matched_keys"] == 2
    assert coverage["transaction_coverage_pct"] == 50.0
    assert coverage["transaction_only_keys"] == 2
    assert coverage["identity_only_keys"] == 1


def test_inspect_join_coverage_detects_duplicates_and_missing_key() -> None:
    tx_df = pd.DataFrame({"TransactionID": [1, 1, 2]})
    id_df = pd.DataFrame({"TransactionID": [1, 2]})

    coverage = inspect_join_coverage(tx_df, id_df)
    assert coverage["transaction_key_is_unique"] is False

    with pytest.raises(KeyError):
        inspect_join_coverage(pd.DataFrame({"other": [1]}), id_df)


def test_summarize_missing_values() -> None:
    df = pd.DataFrame({"a": [1.0, None, 3.0, None], "b": [1, 2, 3, 4]})
    summary = summarize_missing_values(df)
    assert list(summary.index) == ["a", "b"]
    assert summary.loc["a", "missing_count"] == 2
    assert summary.loc["a", "missing_pct"] == 50.0
    assert summary.loc["b", "missing_count"] == 0

    empty_summary = summarize_missing_values(df.iloc[0:0])
    assert (empty_summary["missing_count"] == 0).all()


def test_get_data_dir_env_and_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_dir = tmp_path / "custom_data"
    monkeypatch.setenv("IEEE_FRAUD_DATA_DIR", str(custom_dir))
    assert get_data_dir() == custom_dir

    monkeypatch.delenv("IEEE_FRAUD_DATA_DIR", raising=False)
    existing_default = tmp_path / "default_raw"
    existing_default.mkdir()
    monkeypatch.setattr(config, "DEFAULT_RAW_DATA_DIR", existing_default)
    assert get_data_dir() == existing_default

    missing_default = tmp_path / "missing_default_raw"
    monkeypatch.setattr(config, "DEFAULT_RAW_DATA_DIR", missing_default)
    assert get_data_dir() == config.REPO_RAW_DATA_DIR


def test_loaders_usecols_filtering(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / DATASET_FILES["train_transaction"],
        "TransactionID,isFraud,TransactionDT,TransactionAmt\n"
        "2987000,0,86400,68.5\n",
    )
    _write_csv(
        tmp_path / DATASET_FILES["train_identity"],
        "TransactionID,id_01,DeviceType\n"
        "2987000,-5.0,desktop\n",
    )

    tx_df = load_train_transaction(data_dir=tmp_path, usecols=["TransactionID", "isFraud"])
    id_df = load_train_identity(data_dir=tmp_path, usecols=["TransactionID", "DeviceType"])

    assert list(tx_df.columns) == ["TransactionID", "isFraud"]
    assert list(id_df.columns) == ["TransactionID", "DeviceType"]
    assert tx_df["TransactionID"].dtype == "int64"
    assert id_df["TransactionID"].dtype == "int64"
