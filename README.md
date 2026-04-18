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
* **Blockchain audit log** — immutable record of model inputs, outputs, and explanations

---

## Project Structure

```
.
├── Model.py
│   ├── DataLoader
│   ├── DataSplitter
│   ├── FeatureEncoder
│   ├── FraudDetector              # TabNet wrapper
│   ├── ModelExplainer            # SHAP + LIME
│   └── FraudPipeline
│
├── SyntheticGenerator.py         # NEW: TabDDPM wrapper class
│   └── TabDDPMSynthesizer       # fit() and sample() synthetic data
│
├── Simualated_Blockchain.py
│   ├── Block
│   └── FraudBlockchain
│
└── Fruad_Detection_Pipeline.py
    └── BlockchainFraudPipeline   # train → explain → log
```

---

## TabDDPM Synthetic Data Pipeline

Before training TabNet, the pipeline augments the dataset using **TabDDPM** from Synthyverse.

### Why TabDDPM?

Fraud cases are rare and difficult to model. TabDDPM learns the joint distribution of the dataset and generates **realistic synthetic fraud samples**, improving model generalisation without naive oversampling.

### Synthetic generation flow

```
Original Dataset
      ↓
TabDDPMSynthesizer.fit(real_data)
      ↓
TabDDPMSynthesizer.sample(n)
      ↓
Concatenate with real data
      ↓
Train TabNet on augmented dataset
```

---

## Quickstart

### Install dependencies

```bash
pip install pytorch-tabnet shap lime scikit-learn pandas numpy torch synthyverse
```

---

### Step 1 — Generate synthetic data

```python
from SyntheticGenerator import TabDDPMSynthesizer
import pandas as pd

# ── Load dataset ─────────────────────────────────────────────────────────
    df = pd.read_csv("cleaned_datatset_balanced.csv")
    print(f"Loaded {len(df):,} rows  |  columns: {df.columns.tolist()}\n")

    # ── Initialise generator ─────────────────────────────────────────────────
    generator = SyntheticGenerator(
        epochs=1000,
        scheduler="cosine",
        random_state=42,
    )
    print(generator)

    # ── Fit ──────────────────────────────────────────────────────────────────
    generator.fit(df)

    # ── Generate ─────────────────────────────────────────────────────────────
    X_syn = generator.generate(1000)
    print(f"\nGenerated {len(X_syn):,} synthetic rows.")
    print(X_syn.head())
```

---

### Step 2 — Run the integrated blockchain pipeline

```python
from fraud_pipeline_with_blockchain import BlockchainFraudPipeline

pipeline = BlockchainFraudPipeline(
    dataframe=augmented_df,
    target_column="FRAUD_TYPE",
    model_name="TabNet-FraudDetector",
    version="2.0.0",
)

chain = pipeline.run(n_explain=50, num_lime_features=7)

chain.save("audit_log.json")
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
