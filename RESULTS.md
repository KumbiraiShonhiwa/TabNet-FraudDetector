# Evaluation results

These replace the 0.99 scores in the original paper, which were measured on a test set made mostly of synthetic fraud (Table 4 lists 609 fraud cases, but the dataset has 56).

## How it was tested

- Every test claim comes from the original dataset. Synthetic fraud is learned from, and added to, each fold's training rows only.
- Cross-validation uses 5 folds, repeated twice. Identical claims stay in the same fold, and Patient ID is not an input.
- The date test trains on the earliest 70% of dated claims and tests on the later ones, which hold 24 of the 48 dated fraud cases.
- PR-AUC is the main score. A random model would score about 0.013 in cross-validation and 0.021 in the date test.
- Precision, recall and ROC-AUC for every split are in `results/`, using a 0.5 threshold.
- TabNet, Random Forest and XGBoost see the same splits. None of them is tuned, and all three weight or balance the classes.

## Scores

PR-AUC, averaged over 10 cross-validation folds. The best score in each column is in bold.

| Model | Oversampling | Amounts as published | Amounts restored |
|---|---|---|---|
| XGBoost | None | 0.68 | **0.49** |
| XGBoost | SMOTE | **0.70** | 0.47 |
| XGBoost | TabDDPM | 0.69 | 0.46 |
| Random Forest | None | 0.70 | 0.45 |
| Random Forest | SMOTE | 0.66 | 0.41 |
| Random Forest | TabDDPM | 0.66 | 0.40 |
| TabNet | None | 0.08 | 0.04 |
| TabNet | SMOTE | 0.45 | 0.14 |
| TabNet | TabDDPM | 0.30 | 0.16 |

What this shows:

- **XGBoost and Random Forest beat TabNet.** XGBoost with no oversampling scored higher than TabNet with TabDDPM in 9 of 10 folds, on both versions of the data. The paper reported the opposite.
- **TabNet needs oversampling, but TabDDPM is not clearly better than SMOTE.** TabDDPM beat no oversampling in 10 of 10 folds (published) and 8 of 10 (restored). It beat SMOTE in only 3 and 4.
- **Oversampling makes little difference to the tree models.**

Folds vary widely because each has only 11 or 12 fraud cases. For example, TabNet with TabDDPM ranged from 0.07 to 0.82 on the published amounts.

The date test, which trains on earlier claims, is harder. It is one run with 24 fraud cases, so treat it as a warning, not a ranking. On the published amounts, Random Forest scored 0.56 with no oversampling and TabNet with TabDDPM scored 0.06. On the restored amounts no setup scored above 0.21.

## Is the synthetic fraud any good?

Not yet. The generator learns from only about 38 fraud claims per fold. These are averages over the 11 splits, on the published amounts.

| Check | Paper's learning rate | Current default | Ideal |
|---|---|---|---|
| KS distance | 0.52 | 0.39 | 0 |
| Category coverage | 0.99 | 0.82 | 1 |
| α-precision (typical of real fraud) | 0.07 | 0.37 | 1 |
| β-recall (covers the real variety) | 0.91 | 0.64 | 1 |
| Rows that repeat another synthetic row | 93% | 79% | Low |
| Exact copies of a real training row | 10% | 7% | 0% |

The paper's learning rate (0.00015) leaves the generator undertrained: most samples sit at the lowest or highest real value. The current default (0.002) is more realistic on average but unstable. In half of the 10 folds, 41–71% of the rows were repeats. In the other half, 98–99% were. It did not raise TabNet's score (0.30, against 0.35 with the paper's rate), so better-looking synthetic data did not mean better detection here.

These results confirm the mode collapse and duplication that the paper listed as untested risks. The exact copies also weaken its claim that the synthetic data preserves privacy.

These runs use three generator layers of 256 units. An earlier check of the paper's size (five layers of 1024) on five folds scored no better.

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

Each evaluation takes about 10 minutes on 4 CPU cores. Add `--generator-lr 0.00015` for the paper's learning rate. Per-fold scores are in `results/`.
