# Dataset documentation

This directory separates original data from data generated during preprocessing.

## Raw data location & usage policy

The raw IEEE-CIS Fraud Detection CSV files are stored externally (outside Git) in:

`Z:\ML Fraud Detection\ieee-fraud-detection`

`src/utils/config.py` resolves this directory directly (with optional override via the `IEEE_FRAUD_DATA_DIR` environment variable and fallback to `data/raw/`) so raw files are never duplicated, modified, or committed to Git.

| File | Size (bytes) | Role |
| --- | ---: | --- |
| `train_transaction.csv` | 683,351,067 | Labelled training transactions (`590,540` rows x `394` columns) |
| `train_identity.csv` | 26,529,680 | Auxiliary identity/device records (`144,233` rows x `41` columns) |
| `test_transaction.csv` | 613,194,934 | Unlabelled competition test transactions (`393` columns; `isFraud` absent) |
| `test_identity.csv` | 25,797,161 | Unlabelled competition test identity records |
| `sample_submission.csv` | 6,080,314 | Competition submission template |

## Processed data

Store reproducible outputs of cleaning and feature engineering in `data/processed/`. These files are excluded from Git by `.gitignore`.

## Verified dataset profile (IEEE-CIS Fraud Detection)

- **Name & Source:** IEEE-CIS Fraud Detection (Vesta Corporation e-commerce payment transactions, Kaggle competition dataset).
- **Target definition:** `isFraud` (binary `0`/`1` in `train_transaction.csv`):
  - Legitimate (`0`): `569,877` (`96.501%`)
  - Fraudulent (`1`): `20,663` (`3.499%`)
- **Primary join key:** `TransactionID` (`int64`, 0 nulls, strictly unique in both `train_transaction.csv` and `train_identity.csv`).
  - `144,233` of `590,540` training transactions (`24.4239%`) have a matching identity record (`identity_only_keys = 0`).
- **Temporal field:** `TransactionDT` (`int64`, monotonically non-decreasing—not strictly increasing, with `17,191` duplicate timestamps—ranging from `86,400` to `15,811,131` seconds, spanning `~182.00` days).
- **Transaction schema groups (`394` columns):** `TransactionID`, `isFraud`, `TransactionDT`, `TransactionAmt`, `ProductCD`, `card1`–`card6`, `addr1`–`addr2`, `dist1`–`dist2`, `P_emaildomain`/`R_emaildomain`, `C1`–`C14`, `D1`–`D15`, `M1`–`M9`, `V1`–`V339`.
- **Identity schema (`41` columns):** `TransactionID`, `id_01`–`id_38`, `DeviceType`, `DeviceInfo`.
- **Known limitations & evaluation implications:**
  - Heavy missingness across both tables (`174` transaction columns and `12` identity columns have `>50%` missing values).
  - Many columns (`V1`–`V339`, `C*`, `D*`, `id_*`) are anonymized/engineered without full business definitions, and `TransactionDT` is relative seconds from an undisclosed reference timestamp rather than wall-clock UTC.
  - `test_transaction.csv` does not include `isFraud`, so model evaluation must rely on a chronological holdout test split carved from the labelled training timeline rather than the unlabelled competition test CSVs.
