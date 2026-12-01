# Credit Card Fraud Detection

An end-to-end machine learning project to identify potentially fraudulent credit card transactions while minimizing unnecessary declines of legitimate transactions.

> **Project status:** Initial structure created. Dataset selection and implementation are pending.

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

The dataset has not yet been selected. We will choose it after checking that its fields support the assignment's transaction, timestamp, payment-pattern and customer-activity requirements. See [data/README.md](data/README.md).

## Evaluation

Because fraud detection is an imbalanced classification problem, accuracy alone is not sufficient. The evaluation will include:

- Precision and recall for the fraud class
- F1-score
- Confusion matrix
- Precision-recall curve and average precision (PR-AUC)
- ROC-AUC as a secondary metric
- False-positive and false-negative counts at the selected threshold

The final test set will not be used for model selection or threshold tuning.

## Reproducibility

Random seeds, preprocessing steps, model configurations and evaluation procedures will be documented as the project develops.
