# TabNet FraudDetector + TabDDPM Synthetic Data Pipeline

A healthcare fraud detection system built on TabNet, enhanced with **TabDDPM synthetic data generation**, per-prediction explainability via SHAP and LIME, and an append-only blockchain audit log that records every inference.

---

## Overview

Medical billing fraud is difficult to detect because fraudulent and legitimate claims can look nearly identical. This project strengthens detection by combining:

* A TabNet deep learning classifier
* A TabDDPM diffusion model to generate high-quality synthetic tabular data
* SHAP and LIME explainability
* A tamper-evident blockchain audit trail

```
Real CSV Data
      ↓
TabDDPM Synthetic Generator (data augmentation)
      ↓
Augmented Training Dataset
      ↓
TabNet Classifier → Prediction + Confidence
                              ↓
                    SHAP values + LIME explanation
                              ↓
                      Blockchain Block (SHA-256 linked)
```

---

## Features

* **TabDDPM synthetic generator** — diffusion-based tabular generator used to augment minority fraud patterns before training
* **TabNet classifier** — attention-based tabular deep learning model with built-in feature selection
* **SHAP explanations** — per-feature attribution values for every prediction
* **LIME explanations** — human-readable rule/weight pairs per instance
* **Blockchain audit log** — hash-linked record of model inputs, outputs, and explanations. Editing a saved block breaks the chain check. It is a simulation in one JSON file, so someone who can rewrite the whole file can also rebuild its hashes

---

## Project Structure

```
.
├── Fruad_Detection_Pipeline.py            # Main entry point
│   └── BlockchainFraudPipeline            # split → augment → train → explain → log
├── TabNet_Model.py
│   ├── DataLoader, DataSplitter, FeatureEncoder
│   ├── FraudDetector                      # TabNet wrapper
│   ├── ModelExplainer                     # SHAP + LIME plots
│   └── FraudPipeline                      # TabNet on its own, with plots
├── TabDDPM_Synthetic_Data_Generator.py
│   └── SyntheticGenerator                 # fit(), generate(), evaluate()
├── Simualated_Blockchain.py
│   └── Block, FraudBlockchain
├── evaluate_model.py                      # Cross-validation and date test
├── synthetic_quality.py                   # KS, coverage, α-precision, β-recall, copies
├── restore_amounts.py                     # Repairs amounts lost in the cleaned file
├── medicare_data.py                       # Builds the Medicare provider fraud dataset
├── make_sample_data.py                    # Made-up claims for trying the code
└── tests/
```

---

## TabDDPM Synthetic Data Pipeline

Before training TabNet, the pipeline augments the dataset using **TabDDPM** from Synthyverse.

### Why TabDDPM?

Fraud cases are rare and difficult to model. TabDDPM learns the joint distribution of the dataset and generates synthetic fraud samples for training. On both datasets tested it helps TabNet compared with no oversampling, but it does not clearly beat SMOTE, and plain XGBoost scores higher than TabNet on average. See [RESULTS.md](RESULTS.md).

### Synthetic generation flow

```
Original dataset
      ↓
Split into train / validation / test
      ↓
SyntheticGenerator.fit(training fraud only)
      ↓
Add synthetic fraud to the training split until it is balanced
      ↓
Train TabNet; validate and test on real rows only
```

---

## Quickstart

### Install dependencies

Tested on Python 3.13.

```bash
pip install -r requirements.txt
```

### Get data

Download the [NHIS Healthcare Claims and Fraud Dataset](https://www.kaggle.com/datasets/bonifacechosen/nhis-healthcare-claims-and-fraud-dataset) from Kaggle. The paper uses `cleaned_nhis_with_fraud_types (1).csv` (4,388 claims, 56 of them fraud). Use that original file, not one that already has synthetic rows in it. A full run on it takes about 6 minutes on a 4-core CPU.

To try the code without it, write a made-up file with the same columns. Its fraud pattern is invented, so scores on it mean nothing.

```bash
python make_sample_data.py sample_claims.csv
```

A second dataset covers US Medicare providers, with labels from the government's list of providers excluded for fraud. `medicare_data.py` builds it from two public downloads: the [CMS provider billing files](https://data.cms.gov) and the [OIG exclusion list](https://oig.hhs.gov/exclusions/exclusions_list.asp). See [RESULTS.md](RESULTS.md#reproduce) for the commands.

### Run the whole pipeline

```bash
python Fruad_Detection_Pipeline.py sample_claims.csv --n-explain 50
```

This splits the data, balances the training split with synthetic fraud, trains TabNet, explains 50 test predictions and saves the audit log to `fraud_blockchain_log.json`. Use `--generator-epochs 100` for a quick run, or `--no-augment` to skip the synthetic data.

From Python:

```python
from Fruad_Detection_Pipeline import BlockchainFraudPipeline

pipeline = BlockchainFraudPipeline("sample_claims.csv", version="2.0.0")
chain = pipeline.run(n_explain=50, num_lime_features=7)
chain.save("audit_log.json")
```

### Evaluate it fairly

```bash
python evaluate_model.py claims.csv
```

This runs repeated cross-validation and a train-on-past, test-on-later check, compares TabNet with Random Forest and XGBoost, and checks the quality of the synthetic fraud. See [RESULTS.md](RESULTS.md) for the scores and for problems found in the dataset.

### Run the tests

```bash
pip install pytest
python -m pytest tests
```

---

## What Each Blockchain Block Contains

| Field                          | Description                 |
| ------------------------------ | --------------------------- |
| `metadata.model_name`          | `"TabNet-FraudDetector"`    |
| `metadata.version`             | Version string              |
| `metadata.features`            | Ordered input feature list  |
| `prediction.predicted_class`   | Fraud / Not Fraud           |
| `prediction.confidence_scores` | Output of `predict_proba()` |
| `prediction.input_values`      | Encoded feature values      |
| `shap.shap_values`             | Feature attributions        |
| `lime.lime_contributions`      | Condition/weight pairs      |
| `previous_hash`                | Previous block hash         |
| `hash`                         | Current block hash          |

---

## Dataset Features

| Feature             | Type        |
| ------------------- | ----------- |
| `AGE`               | Numeric     |
| `GENDER`            | Categorical |
| `DATE OF ENCOUNTER` | Date        |
| `DATE OF DISCHARGE` | Date        |
| `Amount Billed`     | Numeric     |
| `DIAGNOSIS`         | Categorical |
| `FRAUD_TYPE`        | Target      |

---

## Dependencies

| Package            | Purpose                     |
| ------------------ | --------------------------- |
| `pytorch-tabnet`   | TabNet classifier           |
| `synthyverse`      | TabDDPM synthetic generator |
| `shap`             | Explainability              |
| `lime`             | Explainability              |
| `torch`            | Backend                     |
| `pandas` / `numpy` | Data handling               |

---

## Key Insight

This system does **not** rely only on a classifier.

It creates a **closed, auditable ML lifecycle**:

> Synthetic data → Model training → Explainable prediction → Immutable audit trail.
