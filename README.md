# TabNet FraudDetector

A healthcare fraud detection system built on [TabNet](https://github.com/dreamquark-ai/tabnet), with per-prediction explainability via SHAP and LIME, and an append-only blockchain audit log that records every inference.

---

## Overview

Medical billing fraud is difficult to detect because fraudulent and legitimate claims can look nearly identical on the surface. This project addresses that by combining a high-accuracy deep learning classifier with two explainability frameworks and a tamper-evident audit trail — so every prediction can be inspected, challenged, and verified.

```
CSV Data  →  TabNet Classifier  →  Prediction + Confidence
                                          ↓
                              SHAP values + LIME explanation
                                          ↓
                                  Blockchain Block (SHA-256 linked)
```

---

## Features

- **TabNet classifier** — attention-based tabular deep learning model with built-in feature selection, trained with SMOTE augmentation and early stopping on AUC
- **SHAP explanations** — `KernelExplainer` produces per-feature attribution values for every prediction, stored as fraud-class (class 1) SHAP scores
- **LIME explanations** — `LimeTabularExplainer` generates human-readable condition/weight pairs per instance (e.g. `"Amount Billed > 5000": -0.08`)
- **Blockchain audit log** — each prediction is sealed into a SHA-256 chained block containing model metadata, inputs, prediction, confidence scores, and both explanation outputs; the chain can be validated and persisted to JSON

---

## Project Structure

```
.
├── Model.py                          # Core ML classes
│   ├── DataLoader                    # CSV ingestion and validation
│   ├── DataSplitter                  # Stratified train/valid/test split
│   ├── FeatureEncoder                # Label encoding + missing value handling
│   ├── FraudDetector                 # TabNet wrapper (train, evaluate, predict)
│   ├── ModelExplainer                # SHAP and LIME plotting utilities
│   └── FraudPipeline                 # Original standalone orchestrator
│
├── Simualated_Blockchain.py          # Blockchain layer
│   ├── ModelMetadata                 # Block section: model name, version, features
│   ├── PredictionRecord              # Block section: class, label, confidence, inputs
│   ├── SHAPRecord                    # Block section: base value + per-feature SHAP
│   ├── LIMERecord                    # Block section: intercept + condition weights
│   ├── Block                         # SHA-256 hashed, linked record
│   └── FraudBlockchain               # Append-only chain with save/load/validate
│
└── fraud_pipeline_with_blockchain.py # Integrated pipeline
    └── BlockchainFraudPipeline       # Single class: train → explain → log
```

---

## Quickstart

### Install dependencies

```bash
pip install pytorch-tabnet shap lime scikit-learn pandas numpy torch
```

### Run the integrated pipeline

```python
from fraud_pipeline_with_blockchain import BlockchainFraudPipeline

pipeline = BlockchainFraudPipeline(
    csv_path="cleaned_datatset_balanced_balanced.csv",
    target_column="FRAUD_TYPE",
    model_name="TabNet-FraudDetector",
    version="1.0.0",
    shap_background_n=100,   # rows used as SHAP background; more = slower but more accurate
)

chain = pipeline.run(
    n_explain=50,            # number of test instances to log into the chain
    num_lime_features=7,     # LIME features per explanation
)

chain.print_chain()          # print all blocks with SHAP/LIME summaries
chain.save("audit_log.json") # persist to disk
```

### Verify chain integrity

```python
from Simualated_Blockchain import FraudBlockchain

chain = FraudBlockchain.load("audit_log.json")
print(chain.is_chain_valid())  # True
```

---

## What Each Block Contains

| Field | Description |
|---|---|
| `metadata.model_name` | Model identifier, e.g. `"TabNet-FraudDetector"` |
| `metadata.version` | Semantic version string |
| `metadata.features` | Ordered list of input feature names |
| `prediction.predicted_class` | `0` = No Fraud, `1` = Fraud |
| `prediction.confidence_scores` | `{"No Fraud": 0.15, "Fraud": 0.85}` |
| `prediction.input_values` | Feature name → encoded value for this instance |
| `shap.shap_values` | Feature → SHAP attribution (fraud class) |
| `shap.top_features` | Features ranked by `|SHAP value|` |
| `lime.intercept` | LIME model intercept for fraud class |
| `lime.lime_contributions` | List of `{condition, weight}` pairs |
| `previous_hash` | SHA-256 of the preceding block |
| `hash` | SHA-256 of this block's full payload |

---

## Dataset

The model was trained on a balanced healthcare billing dataset with the following features:

| Feature | Type |
|---|---|
| `AGE` | Numeric |
| `GENDER` | Categorical |
| `DATE OF ENCOUNTER` | Date |
| `DATE OF DISCHARGE` | Date |
| `Amount Billed` | Numeric |
| `DIAGNOSIS` | Categorical |
| `FRAUD_TYPE` | Target (0 = legitimate, 1 = fraud) |

---

## Dependencies

| Package | Purpose |
|---|---|
| `pytorch-tabnet` | TabNet classifier |
| `shap` | SHAP KernelExplainer |
| `lime` | LIME tabular explainer |
| `scikit-learn` | Preprocessing, metrics, train/test split |
| `torch` | TabNet backend |
| `pandas` / `numpy` | Data handling |
