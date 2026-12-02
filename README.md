# Credit Card Fraud Detection

An end-to-end machine learning project to identify potentially fraudulent credit card transactions while minimizing unnecessary declines of legitimate transactions.

> **Project status:** Complete (Stages 1–8: EDA, chronological preprocessing, feature engineering, model selection, threshold optimization, E7 prediction pipeline, FastAPI service, tests, and final report). See [reports/FINAL_REPORT.md](reports/FINAL_REPORT.md).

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

## Completed workflow

1. Dataset loading and understanding
2. Exploratory data analysis
3. Chronological splitting and preprocessing
4. Stateless feature engineering
5. Baseline model training and comparison
6. Threshold optimization and baseline holdout evaluation
7. Behavioral and historical fraud-rate feature ablations
8. E7 model training and inference pipeline
9. FastAPI service and automated testing

*(Models used fixed baseline hyperparameters across model families and feature sets; automated hyperparameter tuning remains future work.)*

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

## Data Preparation, Splitting & Imbalance Handling

- **Chronological split ([src/data/split.py](src/data/split.py)):** Target `70 / 15 / 15` split (`train`: `413,378`, `val`: `88,581`, `test`: `88,581`) snapped to `TransactionDT` group boundaries so identical timestamps are never split across partitions (`train_max_dt = 10,437,996 < val_min_dt = 10,438,003`; `val_max_dt = 13,151,840 < test_min_dt = 13,151,880`).
- **Leak-free preprocessing ([src/features/preprocess.py](src/features/preprocess.py)):** Fitted on `train` only. Drops columns `> 90%` missing in `train` (`12` columns), applies median imputation (`float32`), and fills missing categoricals with `"<MISSING>"`. Uses sparse `OneHotEncoder` + `StandardScaler` for Logistic Regression (`2,513` cols) and `OrdinalEncoder(unknown_value=-1)` for tree baselines.
- **Class imbalance:** Addressed directly via training-derived weighting (`class_weight="balanced"` / `"balanced_subsample"` and LightGBM `scale_pos_weight = 27.4343`) rather than synthetic oversampling, preserving ranking order without memory blow-up.

## Model Comparison & Selection Rationale

All model comparisons were conducted on the same chronological validation split (`val`: `88,581` rows, `3,042` frauds, `RANDOM_SEED = 42`):

| Stage / Model | Features | AP (`pr_auc`) | ROC-AUC | Selected Val `t` | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 5 Logistic Regression | `2,513` *(CSR)* | 0.414252 | 0.848874 | 0.500000 *(default)* | 0.124458 | 0.736358 | 0.212928 |
| Stage 5 Random Forest | `430` | 0.465026 | 0.876556 | 0.500000 *(default)* | 0.314062 | 0.553583 | 0.400762 |
| Stage 5 LightGBM (`rel_day` included) | `430` | 0.568156 | 0.917897 | 0.500000 *(default)* | 0.268227 | 0.723208 | 0.391320 |
| **E0** (Stage 5 LightGBM, no `rel_day`) | `429` | 0.569732 | **0.923202** | 0.771335 *(max-F1)* | 0.613076 | 0.490138 | 0.544757 |
| **E5** (`E0` + 6 single-key fraud rates) | `435` | 0.583954 | 0.921461 | 0.838764 *(max-F1)* | 0.675527 | 0.484550 | 0.564319 |
| **E6** (`E0` + 3 composite fraud rates) | `432` | 0.594208 | 0.912613 | 0.879333 *(max-F1)* | 0.696128 | **0.502301** | **0.583540** |
| **E7** (`E0` + all 9 fraud rates) | `438` | **0.596501** | 0.918990 | 0.881829 *(max-F1)* | **0.712289** | 0.485865 | 0.577682 |

- **Why E7 was selected:** Dropping monotonic `rel_day` improved out-of-time generalization (`0.5682 → 0.5697` AP), and adding the 9 strictly chronological (`< TransactionDT`) smoothed fraud-rate encodings (`E5 + E6`) raised validation AP to **`0.596501`** (`+0.026769` over `E0`), cut validation false positives from `941` to **`597`** (`71.23%` precision), and achieved the highest `Recall @ 50% precision` (`59.27%`).
- **Distinction between E0 Holdout vs. E7 Validation Metrics:**
  - **E0 Holdout Test** (`88,581` rows, evaluated once in Stage 6 at frozen `t = 0.771335`): `AP = 0.523902`, `ROC-AUC = 0.897929`, `Precision = 0.552187`, `Recall = 0.466753`, `F1 = 0.505889` (`FP = 1,167`, `FN = 1,644`).
  - **E7 Validation Only** (`88,581` rows, `t = 0.881829`): `AP = 0.596501`, `ROC-AUC = 0.918990`, `Precision = 0.712289`, `Recall = 0.485865`, `F1 = 0.577682`. E7 has **no holdout metrics** because the holdout split remained locked after Stage 6.

## Evaluation

Because of the `3.499%` fraud prevalence, models were ranked primarily by Average Precision (`pr_auc` via `sklearn.metrics.average_precision_score`), alongside `ROC-AUC`, precision, recall, F1-score, alert rate, and confusion-matrix counts at the selected cutoff. Feature ablations (`E0–E7`), model selection, and `max_f1` threshold selection used only the chronological validation split; the locked holdout split was evaluated once on the Stage 5/6 `E0` baseline (`stage6_final_evaluation.json`) and was not used to evaluate `E7`.

## Reproducibility

Random seeds (`RANDOM_SEED = 42`), chronological split boundaries, preprocessing steps, model configurations, and evaluation procedures are recorded in `src/` and `reports/evaluation/`.

## Prediction Pipeline & FastAPI Service (Stage 7 — E7)

The selected inference candidate (**E7**) combines the Stage 5 LightGBM configuration (without `rel_day`, `scale_pos_weight = 27.4343`) with 9 strictly chronological historical fraud-rate features (`438` total features: `409` numeric + `29` categorical).

- **Validation metrics only (`val`: `88,581` rows, `3,042` frauds; holdout test not accessed for E7):**
  - Average Precision (`pr_auc`): `0.596501`
  - ROC-AUC: `0.918990`
  - Validation `max_f1` threshold: `0.881829` (`Precision = 0.712289`, `Recall = 0.485865`, `F1 = 0.577682`, `FP = 597`, `FN = 1,564`, `Alert Rate = 2.3425%`)

### Model Artifacts

Run `python -m src.models.train_e7` to train on the chronological training split (`413,378` rows) and persist locally under `models/` (gitignored):

- `models/e7_fraud_model.joblib` — self-contained bundle (`LGBMClassifier`, fitted `ColumnTransformer`, frozen `ChronologicalTargetEncoder`, feature schema, and validation-selected threshold)
- `models/e7_target_encoder.joblib` — frozen end-of-training historical fraud-rate state
- `models/e7_preprocessor.joblib` — fitted tree preprocessing pipeline

### Running the API

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- **`GET /health`**: returns service readiness, loaded model name, and active decision threshold (`503` if the model bundle fails to load).
- **`POST /predict`**: validates incoming transaction JSON (`TransactionDT >= 0`, `TransactionAmt >= 0`, finite numbers), fills omitted optional columns safely, applies Stage 4 features + frozen E7 historical fraud-rate encoding + Stage 3 preprocessing, and returns the fraud risk score and thresholded class.

**Example request (`POST /predict`):**

```json
{
  "TransactionID": 9900001,
  "TransactionDT": 16000000,
  "TransactionAmt": 49.95,
  "ProductCD": "W",
  "card1": 9500,
  "card2": 321.0,
  "card4": "visa",
  "card6": "debit",
  "addr1": 315.0,
  "P_emaildomain": "yahoo.com"
}
```

**Example response:**

```json
{
  "transaction_id": 9900001,
  "fraud_risk_score": 0.118631,
  "predicted_class": 0,
  "threshold": 0.881829,
  "model_name": "lightgbm_e7",
  "probability_note": "Fraud risk score is an uncalibrated ranking score from a weighted LightGBM model; predicted_class compares this score against the validation-selected threshold."
}
```

### Known Limitations (E7 Pipeline)

- **Unmet stretch target (`80%` recall at `50%` precision):** None of `E0–E7` achieved `Recall >= 80%` and `Precision >= 50%` simultaneously on the chronological validation split (`3.43%` fraud prevalence). For E7, achieving `80%` recall lowers precision to `19.54%` (`14.06%` alert rate), while holding `>= 50%` precision achieves `59.27%` recall (`4.07%` alert rate).
- **Uncalibrated scores:** Because the model is trained with `scale_pos_weight = 27.4343`, `fraud_risk_score` is a ranking score rather than a calibrated posterior probability.
- **Frozen training encoder:** Historical fraud-rate lookups in `ChronologicalTargetEncoder` reflect end-of-training statistics (`smoothing = 20.0`) and do not update online with unverified live labels; periodic retraining is required in production.
- **Validation-only selection:** E7 was selected and thresholded on the chronological validation split; holdout evaluation was completed once on the Stage 5/6 E0 baseline (`stage6_final_evaluation.json`) and was not repeated for E7.
- **Partial payloads:** Omitted optional fields (`V1`–`V339`, `C*`, `D*`, `id_*`) default to missing and are imputed by the fitted training medians / `<MISSING>` category, which may reduce score fidelity compared with full payloads.
