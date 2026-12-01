# Dataset documentation

This directory separates original data from data generated during preprocessing.

## Raw data

Place the original, unmodified dataset in `data/raw/`.

Do not edit raw files. Keep large datasets out of Git; this repository's `.gitignore` excludes files in this directory.

## Processed data

Store reproducible outputs of cleaning and feature engineering in `data/processed/`. These files are also excluded from Git by default.

## Dataset selection checklist

Before choosing a dataset, verify:

- It contains a transaction-level fraud label.
- It includes transaction amount and a usable time or timestamp field.
- Its documentation explains the available transaction and customer-related attributes.
- Its licensing and download terms allow use for this assignment.
- Its data limitations (for example, synthetic or anonymized fields) are clearly documented.

The dataset has not been selected yet. We will record its name, source, license, schema, target definition and known limitations here once verified.
