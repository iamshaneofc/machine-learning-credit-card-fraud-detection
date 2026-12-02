# Final Assignment Report: Credit Card Fraud Detection

**Repository:** `iamshaneofc/machine-learning-credit-card-fraud-detection`  
**Selected Inference Model:** LightGBM **E7** (`models/e7_fraud_model.joblib`, local artifact)  
**Reproducibility Seed:** `RANDOM_SEED = 42`

---

## 1. Dataset & Problem Overview

Fraudulent card-not-present transactions represent a rare, high-cost minority class where catching fraud (recall) must be balanced against unnecessary customer declines (false positives / precision).

- **Dataset:** IEEE-CIS Fraud Detection (Vesta Corporation e-commerce payment dataset):
  - `train_transaction.csv`: `590,540` rows × `394` columns (`isFraud`: `20,663` positive / `3.499%`, `569,877` negative / `96.501%`).
  - `train_identity.csv`: `144,233` rows × `41` columns (`24.4239%` coverage across training transactions, `0` orphan identity keys).
  - Left-joined 1-to-1 on `TransactionID` into `590,540 × 435` (adding `has_identity`).
  - `test_transaction.csv` (`393` columns) lacks `isFraud`, so all evaluation uses a chronological holdout split carved from the labelled training timeline (`TransactionDT`: `86,400` to `15,811,131` seconds, `~182` days, monotonically non-decreasing with `17,191` duplicate timestamps).

---

## 2. Methodology

### 2.1 Chronological Splitting & Anti-Leakage Discipline
- Sorted deterministically by `(TransactionDT, TransactionID)` and split into **70% Train / 15% Validation / 15% Holdout Test** ([src/data/split.py](file:///Z:/ML%20Fraud%20Detection/machine-learning-credit-card-fraud-detection/src/data/split.py)), snapping boundaries to `TransactionDT` groups so identical timestamps never cross split boundaries:
  - `train`: `413,378` rows (`14,538` frauds, `3.5169%`, `TransactionDT` `86,400 .. 10,437,996`)
  - `val`: `88,581` rows (`3,042` frauds, `3.4341%`, `TransactionDT` `10,438,003 .. 13,151,840`)
  - `test` *(holdout)*: `88,581` rows (`3,083` frauds, `3.4804%`, `TransactionDT` `13,151,880 .. 15,811,131`)

### 2.2 Preprocessing & Imbalance Strategy
- **Train-only feature filtering & preprocessing ([src/features/preprocess.py](file:///Z:/ML%20Fraud%20Detection/machine-learning-credit-card-fraud-detection/src/features/preprocess.py)):** Excluded `TransactionID`, `TransactionDT`, and `isFraud`; dropped `12` columns exceeding `90%` missingness in `train`; median-imputed numeric columns (`float32`); imputed missing categoricals with `"<MISSING>"` to preserve channel-missingness signal.
- **Model-appropriate encoding:** Sparse `OneHotEncoder` + `StandardScaler` (`2,513` CSR cols) for Logistic Regression; `OrdinalEncoder(unknown_value=-1)` for tree baselines (acknowledging artificial integer ordering as a practical baseline).
- **Imbalance handling:** Cost-weighted loss (`class_weight="balanced"` / `"balanced_subsample"` and LightGBM `scale_pos_weight = 27.4343`) computed strictly from `train` labels.

### 2.3 Feature Engineering & Behavioral Ablations
- **Stage 4 stateless features ([src/features/build_features.py](file:///Z:/ML%20Fraud%20Detection/machine-learning-credit-card-fraud-detection/src/features/build_features.py)):** `rel_day` (later ablated out), `rel_hour`, `rel_hour_sin`, `rel_hour_cos`, `TransactionAmt_log1p`, and 5 informative `is_missing_*` flags (`R_emaildomain`, `P_emaildomain`, `DeviceType`, `dist1`, `addr1`).
- **Stage 5 `rel_day` ablation:** Removing monotonic `rel_day` improved LightGBM validation AP (`0.568156 → 0.569732`) and ROC-AUC (`0.917897 → 0.923202`) because out-of-time validation days do not overlap training days.
- **Stage 6.1–6.3 causal behavioral & fraud-rate features ([src/features/behavioral.py](file:///Z:/ML%20Fraud%20Detection/machine-learning-credit-card-fraud-detection/src/features/behavioral.py)):**
  - `E1–E3` (`card1`-only frequency, spending stats, and address/email novelty) added slight noise (`AP 0.5627–0.5653`) because `card1` is a coarse issuer/program bucket rather than an individual user ID.
  - Isolating **strictly chronological (`< TransactionDT`) smoothed historical fraud rates** (`smoothing = 20.0`, atomic read-before-update batches, frozen end-of-training lookup for validation/inference without reading validation labels) improved validation AP strongly in `E5`, `E6`, and `E7`.

---

## 3. Validation Comparison (`E0`, `E5`, `E6`, `E7`)

Evaluated on the identical chronological validation split (`88,581` rows, `3,042` frauds, fixed LightGBM configuration, `RANDOM_SEED = 42`):

| Experiment | Description | Features | AP (`pr_auc`) | ROC-AUC | Max-F1 `t` | Precision | Recall | F1 | FP | FN | Alert Rate (%) | Precision @ 80% Recall | Recall @ 50% Precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E0** | Baseline LightGBM (no `rel_day`) | 429 | 0.569732 | **0.923202** | 0.771335 | 0.613076 | 0.490138 | 0.544757 | 941 | 1,551 | 2.7455 | 0.199656 | 0.561473 |
| **E5** | `E0` + 6 single-key fraud rates | 435 | 0.583954 | 0.921461 | 0.838764 | 0.675527 | 0.484550 | 0.564319 | 708 | 1,568 | 2.4633 | **0.207146** | 0.590730 |
| **E6** | `E0` + 3 composite fraud rates | 432 | 0.594208 | 0.912613 | 0.879333 | 0.696128 | **0.502301** | **0.583540** | 667 | **1,514** | 2.4780 | 0.184059 | 0.591387 |
| **E7** | `E0` + all 9 fraud rates (`E5 + E6`) | 438 | **0.596501** | 0.918990 | 0.881829 | **0.712289** | 0.485865 | 0.577682 | **597** | 1,564 | **2.3425** | 0.195392 | **0.592702** |

---

## 4. Final E7 Metrics vs. E0 Holdout Metrics

- **Selected Final Model (`E7` — Validation Metrics Only):**
  - Average Precision (`pr_auc`): **`0.596501`** (`+0.026769` over `E0`)
  - ROC-AUC: **`0.918990`**
  - Operating point (`max_f1` threshold `0.881829`): Precision `0.712289`, Recall `0.485865`, F1 `0.577682`, `TP = 1,478`, `FP = 597`, `FN = 1,564`, `TN = 84,942`, Alert Rate `2.3425%`.
  - *Note:* `E7` was not evaluated on the holdout split to preserve the integrity of the single-use holdout check conducted in Stage 6.
- **Stage 6 Baseline (`E0`) Holdout Test Metrics (for reference):**
  - Evaluated once on `88,581` holdout rows (`3,083` frauds) at frozen `t = 0.771335`: `AP = 0.523902`, `ROC-AUC = 0.897929`, Precision `0.552187`, Recall `0.466753`, F1 `0.505889` (`TP = 1,439`, `FP = 1,167`, `FN = 1,644`, `TN = 84,331`, Alert Rate `2.9419%`).
  - The validation-to-holdout drop (`0.5697 → 0.5239` AP) reflects expected out-of-time drift over the final ~30 days.

---

## 5. Threshold Trade-Off Analysis

Because `scale_pos_weight = 27.4343` shifts raw scores upward, threshold selection on `precision_recall_curve` (validation only) controls operational trade-offs without calibrating probabilities:

- **High-precision / Max-F1 regime (`E7`, `t = 0.881829`):** Precision `71.23%`, Recall `48.59%`, Alert Rate `2.34%` (`597` false alarms).
- **50%-precision operating point (`E7`, `t = 0.745224`):** Recall `59.27%`, Alert Rate `4.07%`.
- **80%-recall operating point (`E7`, `t = 0.338459`):** Precision drops to `19.54%`, Alert Rate `14.06%`.
- **Stretch target `(Recall >= 80%, Precision >= 50%)`:** **Not achieved** by any tested configuration (`E0–E7`).

---

## 6. API Implementation

- **Inference module ([src/models/predict.py](file:///Z:/ML%20Fraud%20Detection/machine-learning-credit-card-fraud-detection/src/models/predict.py)):** Loads `models/e7_fraud_model.joblib`, validates `TransactionDT >= 0` and `TransactionAmt >= 0`, fills omitted optional fields safely, applies Stage 4 features + frozen `ChronologicalTargetEncoder` + Stage 3 `ColumnTransformer` + LightGBM scoring, and outputs `fraud_risk_score`, `predicted_class`, and `threshold`.
- **FastAPI service ([app/main.py](file:///Z:/ML%20Fraud%20Detection/machine-learning-credit-card-fraud-detection/app/main.py), [app/schemas.py](file:///Z:/ML%20Fraud%20Detection/machine-learning-credit-card-fraud-detection/app/schemas.py)):**
  - `GET /health`: returns readiness (`200`) or `503` if the model bundle fails to load.
  - `POST /predict`: Pydantic validation (`422` on negative/missing/non-finite fields, sanitized `RequestValidationError` handler), unseen category tolerance, and explicit `probability_note` clarifying that `fraud_risk_score` is an uncalibrated ranking score.

---

## 7. Limitations & Future Improvements

1. **Unmet 80% recall / 50% precision target:** Single-transaction features plus frozen historical fraud rates on `3.43%` prevalence do not reach both thresholds simultaneously.
2. **Uncalibrated scores:** Platt scaling or isotonic regression fitted on a dedicated calibration fold would convert ranking scores into calibrated probabilities.
3. **Static frozen target-rate state:** `ChronologicalTargetEncoder` reflects end-of-training fraud rates and requires scheduled retraining or a streaming feature store with delayed chargeback feedback in production.
4. **Entity resolution & tuning:** Reconstructing finer cardholder-level entities (beyond `card1 + addr1 + P_emaildomain` using `D1`-aligned cohorts), tuning LightGBM regularization/learning rate, and ensembling diverse GBDT families (LightGBM + XGBoost/CatBoost) are natural next steps.
