# Credit Card Fraud Detection

An end-to-end machine learning project to identify potentially fraudulent credit card transactions while minimizing unnecessary declines of legitimate transactions.

> **Project status:** Stages 1–4 complete (Dataset Understanding, Validated Merge & EDA, Chronological Splitting & Preprocessing, Feature Engineering). Stage 5 (Model Development) pending.

## Problem

Fraudulent transactions are rare compared with legitimate transactions. A useful detection system must therefore address class imbalance and balance fraud detection (recall) against false alarms (precision).

The assignment asks for a machine learning-based system that analyzes transaction patterns and identifies potentially fraudulent transactions during transaction processing.

## Objectives

- Explore transaction amounts, timestamps, payment patterns, customer activity and available transaction attributes.
- Understand the distribution of legitimate and fraudulent transactions.
- Build a reproducible preprocessing and feature-engineering workflow.
- Train and compare classification models.
- Handle class imbalance without leaking information between training and evaluation data.
- Select a decision threshold using validation data, based on the cost of false positives and false negatives.
- Evaluate the final model on an untouched test set.
- Document model limitations and provide a prediction interface.

## Planned workflow

1. Dataset selection and data understanding
2. Exploratory data analysis
3. Data validation and preprocessing
4. Feature engineering
5. Train, validation and test split
6. Baseline model
7. Imbalance handling and model comparison
8. Hyperparameter tuning
9. Decision-threshold selection
10. Final evaluation and interpretability
11. Prediction interface and tests

## Repository structure

- `data/raw/`: original dataset files (not committed)
- `data/processed/`: derived datasets (not committed unless small and explicitly appropriate)
- `notebooks/`: exploration and experiments
- `src/`: reusable project code
- `models/`: locally saved model artifacts (not committed)
- `reports/`: evaluation outputs and figures
- `tests/`: automated tests
- `app/`: prediction application/API

## Setup

Use Python 3.10 or later.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

This project uses the **IEEE-CIS Fraud Detection** dataset (`train_transaction.csv`: `590,540 x 394`; `train_identity.csv`: `144,233 x 41`), left-joined 1-to-1 on `TransactionID` into `590,540 x 435` (including the `has_identity` indicator). Because `test_transaction.csv` (`393` columns) does not include `isFraud`, all model validation and final test evaluation use a chronological holdout split from the labelled training timeline. See [data/README.md](data/README.md) and [notebooks/01_dataset_understanding.ipynb](notebooks/01_dataset_understanding.ipynb).

## Key EDA findings & implications

From [notebooks/02_exploratory_data_analysis.ipynb](notebooks/02_exploratory_data_analysis.ipynb) (training data only; figures in `reports/figures/`):

- **Class imbalance:** `20,663` fraudulent transactions (`3.499%`) vs. `569,877` legitimate (`96.501%`).
  - *Implication:* Use PR-AUC as the primary ranking metric (with ROC-AUC secondary), handle class imbalance without leakage, and tune decision thresholds on validation data.
- **Temporal drift (`TransactionDT`):** Daily volume (`2,048`–`6,852`) and fraud rate shift across the `182`-day relative offset (`2.5317%` in days `1–30` vs. `4.00%–4.04%` in days `31–90` and `3.41%–3.48%` in days `121–185`), with `17,191` duplicate timestamps.
  - *Implication:* Split train/validation/holdout-test **chronologically** (keeping tied `TransactionDT` timestamps together), never randomly.
- **Identity coverage (`has_identity`):** Transactions with identity records (`24.4239%`, `n=144,233`) show a `7.8470%` fraud rate vs. `2.0939%` without (`n=446,307`), reflecting product/channel mix rather than a direct causal driver.
  - *Implication:* Retain `has_identity` as an explicit feature.
- **Channel, card & amount patterns (`min_count = 500`):** Elevated fraud rates appear in `ProductCD == 'C'` (`11.6873%`, `n=68,519`), `mobile` (`10.1662%`, `n=55,645`), `credit` cards (`6.6785%`, `n=148,986`), and both small `(0, 25]` (`6.1972%`, `n=50,829`) and larger `>200` amounts (`~4.41%`).
  - *Implication:* Use non-linear tree models alongside a linear baseline, and encode categoricals strictly on the training split.
- **Informative missingness:** Missingness differs by up to `31–32` percentage points between classes on `R_emaildomain` and `id_*` fields due to channel-specific collection.
  - *Implication:* Preserve missingness signal via explicit `<MISSING>` categories and missingness indicators fitted on the training split only.

## Engineered features (Stage 4)

Implemented in [src/features/build_features.py](src/features/build_features.py) as deterministic, row-wise transformations with zero future or target leakage (`+10` features, expanding retained model inputs from `420` to `430` under the `0.90` training-missingness threshold):

- **Relative time features** (from `TransactionDT`, treated strictly as a relative offset):
  - `rel_day` (`TransactionDT // 86400`): captures coarse relative-day regime shifts observed in EDA (note: monotonic across chronological splits, so out-of-time generalization should be verified during modeling).
  - `rel_hour` (`(TransactionDT % 86400) / 3600.0`): captures the 24-hour relative activity cycle.
  - `rel_hour_sin`, `rel_hour_cos`: cyclical sine/cosine encoding of the 24-hour cycle so linear models treat hour `23.9` and hour `0.1` as adjacent.
- **Transaction amount:**
  - `TransactionAmt_log1p` (`log1p(TransactionAmt)`): compresses extreme right-skew (`0.251`–`31,937.391`) for linear models while retaining the original `TransactionAmt`.
- **Informative missingness indicators** (`is_missing_*`, `int8`):
  - `is_missing_R_emaildomain`, `is_missing_P_emaildomain`, `is_missing_DeviceType`, `is_missing_dist1`, `is_missing_addr1`: capture channel- and telemetry-linked missingness gaps identified in Stage 2 without creating redundant flags for every column.
- **Retained attributes & boundaries:** Existing categorical features (`ProductCD`, `card4`, `card6`, email domains, `DeviceType`) are preserved for Stage 3's train-only encoders (`OneHotEncoder` for linear, `OrdinalEncoder` baseline for trees). `TransactionID`, `TransactionDT`, and `isFraud` remain excluded from model inputs.

## Evaluation

Because fraud detection is an imbalanced classification problem, accuracy alone is not sufficient. The evaluation will include:

- Precision and recall for the fraud class
- F1-score
- Confusion matrix
- Precision-recall curve and Average Precision (AP, reported as `pr_auc` via `sklearn.metrics.average_precision_score`)
- ROC-AUC as a secondary metric
- False-positive and false-negative counts at the selected threshold

The final test set will not be used for model selection or threshold tuning.

## Reproducibility

Random seeds, preprocessing steps, model configurations and evaluation procedures will be documented as the project develops.
