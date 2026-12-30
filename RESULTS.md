# Evaluation results

These replace the 0.99 scores in the original paper, which were measured on a test set made mostly of synthetic fraud (Table 4 lists 609 fraud cases, but the dataset has 56).

## How it was tested

- Every test claim comes from the original dataset. Synthetic fraud is learned from, and added to, each fold's training rows only.
- Cross-validation uses 5 folds, repeated twice. Identical claims stay in the same fold, and Patient ID is not an input.
- The date test trains on the earliest 70% of dated claims and tests on the later ones, which hold 24 of the 48 dated fraud cases.
- PR-AUC is the main score. A random model would score about 0.013 in cross-validation and 0.021 in the date test.
- Precision and recall use a 0.5 threshold.

## Scores

Cross-validation values are the mean over 10 test folds, with the lowest and highest fold in brackets. The date test is a single run.

**Amounts as published**

| Test | Synthetic fraud | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|
| Cross-validation | Yes | 0.38 (0.11–0.73) | 0.91 | 0.33 | 0.50 |
| Cross-validation | No | 0.08 (0.03–0.21) | 0.67 | 0.07 | 0.34 |
| Later claims | Yes | 0.27 | 0.82 | 0.52 | 0.46 |
| Later claims | No | 0.23 | 0.71 | 0.35 | 0.25 |

**Amounts restored from the raw file**

| Test | Synthetic fraud | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|
| Cross-validation | Yes | 0.18 (0.03–0.47) | 0.80 | 0.13 | 0.48 |
| Cross-validation | No | 0.04 (0.01–0.12) | 0.61 | 0.03 | 0.42 |
| Later claims | Yes | 0.06 | 0.68 | 0.12 | 0.17 |
| Later claims | No | 0.04 | 0.71 | 0.00 | 0.00 |

TabDDPM's synthetic fraud raised PR-AUC in all 10 folds with the published amounts, and in 8 of 10 with the restored amounts. Both versions balance the classes while training TabNet, so the gain is not just from seeing more fraud rows.

These runs use a generator with three layers of 256 units to keep 44 training runs practical. The paper's larger network was no better: on the same five folds its mean PR-AUC was 0.24, against 0.38 for the smaller one.

## The labels are a bigger limit than the model

Two simple rules reproduce 55 of the 56 fraud labels with no false alarms:

- **Wrong Diagnosis:** all 37 claims from male patients with "CYESIS" (pregnancy) in the diagnosis carry this label. Only one other claim does.
- **Phantom Billing:** all 18 of these are in the first 131 rows, and they are exactly the claims there above 10,000. The 25 claims above 10,000 in later rows are all labelled "No Fraud".

So the labels look rule-made, not like confirmed investigations. That is an inference from the data; the dataset's author has not confirmed it. The scores above measure how well a model recovers those rules, not how well it would catch real fraud.

The published file also sets 3,932 billed amounts to 0. Each has a comma in the raw file, such as "9,100.00". After restoring them, 1,537 claims above 10,000 are labelled "No Fraud", against 18 labelled "Phantom Billing". The labels seem to have been assigned after the amounts were lost, so scores fall when the amounts are corrected.

## Reproduce

```bash
python restore_amounts.py "cleaned_nhis_with_fraud_types (1).csv" "PROJECT RESEARCH final.csv" restored.csv
python evaluate_model.py "cleaned_nhis_with_fraud_types (1).csv" --output published_amounts.json
python evaluate_model.py restored.csv --output restored_amounts.json
```

Each evaluation takes about 7 minutes on 4 CPU cores. Per-fold scores are in `results/`.
