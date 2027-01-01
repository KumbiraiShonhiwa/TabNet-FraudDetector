# Evaluation results

These replace the 0.99 scores in the original paper, which were measured on a test set made mostly of synthetic fraud (Table 4 lists 609 fraud cases, but the dataset has 56).

## In short

- **Plain tree models are the better choice.** XGBoost and Random Forest with no oversampling score higher on average than TabNet with any oversampling, on both datasets. The paper reported the opposite.
- **Synthetic fraud helps TabNet, but not more than SMOTE, and does not help the tree models.**
- **The NHIS fraud labels look rule-made,** so a second dataset with documented labels was added.
- **On Medicare data, billing totals give a weak but real signal.** It can help choose whom to review first. It cannot decide who committed fraud.

## The datasets

| | NHIS claims | Medicare providers |
|---|---|---|
| One row is | A claim | A provider's billing for a year |
| Fraud label | Undocumented, looks rule-made | Later excluded from federal health programs for fraud |
| Used for cross-validation | 4,388 claims, 56 fraud | 20,270 providers from 2016, 270 fraud |
| Used as the later test | 1,151 later claims, 24 fraud | 1.2 million providers from 2021, 263 fraud |

The Medicare data joins [CMS billing totals](https://data.cms.gov) with the [OIG exclusion list](https://oig.hhs.gov/exclusions/exclusions_list.asp), downloaded on 1 January 2027. A provider counts as fraud if, within five years of the billing year, they were excluded for a health program crime (1128a1), felony health care fraud (1128a3), or fraud and kickbacks (1128b7). Providers excluded for other reasons, such as losing a licence, are left out. The 2016 file keeps every fraud case and 20,000 randomly chosen other providers.

## How it was tested

- Every test row is real. Synthetic fraud is learned from, and added to, each fold's training rows only.
- Cross-validation uses 5 folds, repeated twice. Identical claims stay in the same fold, and patient and provider IDs are not inputs.
- The NHIS later test trains on the earliest 70% of dated claims. The Medicare one trains on 2016, whose labels were all known by the end of 2021, and tests on 2021 without the providers seen in training.
- PR-AUC is the main score. A random model scores about 0.013 in cross-validation on both datasets.
- None of the models is tuned. All of them weight or balance the classes.

## Cross-validation scores

Mean PR-AUC over 10 folds. The best score in each column is in bold.

| Model | Oversampling | NHIS, as published | NHIS, amounts restored | Medicare |
|---|---|---|---|---|
| XGBoost | None | 0.68 | **0.49** | **0.13** |
| XGBoost | SMOTE | **0.70** | 0.47 | 0.12 |
| XGBoost | TabDDPM | **0.70** | 0.47 | 0.11 |
| Random Forest | None | **0.70** | 0.45 | **0.13** |
| Random Forest | SMOTE | 0.66 | 0.41 | 0.11 |
| Random Forest | TabDDPM | 0.63 | 0.37 | 0.12 |
| TabNet | None | 0.08 | 0.04 | 0.06 |
| TabNet | SMOTE | 0.45 | 0.14 | 0.11 |
| TabNet | TabDDPM | 0.22 | 0.12 | 0.10 |

Single folds vary a lot, so small gaps mean little. Fold by fold:

- XGBoost with no oversampling beat TabNet with TabDDPM in 10 of 10 folds on both NHIS versions, and in 8 of 10 on Medicare.
- TabNet with TabDDPM beat TabNet alone in 9, 7 and 8 of 10 folds (in the column order above), but beat TabNet with SMOTE in only 1, 3 and 4.

## Testing on a later year

On Medicare, the 2021 test has the real fraud rate: 263 in 1.2 million, or 0.02%. ROC-AUC was between 0.72 and 0.78 for every setup, so the models do rank fraud above average.

Picking 500 providers at random would find about 0.1 fraud cases. The 500 highest scores from the tree models held 4 to 8, and from TabNet 0 or 1. That is far better than chance, but more than 98% of those flagged were not excluded for fraud.

On the NHIS later claims, Random Forest with no oversampling scored best as published (0.56) and XGBoost with TabDDPM scored best with amounts restored (0.23). TabNet with TabDDPM scored 0.06 and 0.03. These are single runs with 24 fraud cases.

## Is the synthetic fraud any good?

It is now. Synthyverse's TabDDPM feeds categories to its network as log-probabilities, which drowned out the numeric columns when there were many categories. Sampling then ran off to values thousands of times too large, and these became the lowest or highest real value. The generator here fixes that.

Averages over 11 splits:

| Check | NHIS before | NHIS fixed | Medicare before | Medicare fixed | Ideal |
|---|---|---|---|---|---|
| KS distance | 0.39 | 0.06 | 0.55 | 0.06 | 0 |
| α-precision (typical of real fraud) | 0.37 | 0.93 | 0.00 | 0.93 | 1 |
| β-recall (covers the real variety) | 0.64 | 0.97 | 0.01 | 1.00 | 1 |
| Rows that repeat another synthetic row | 79% | 33% | 45% | 0% | Low |
| Exact copies of a real training row | 7% | 25% | 0% | 0% | 0% |

- **Copying is a problem on NHIS.** With about 38 fraud claims to learn from, a quarter of the synthetic rows are exact copies, and most others are very close to one. The paper's privacy claim does not hold there.
- **Better synthetic data did not improve detection.** After the fix, TabNet with TabDDPM went from 0.30 to 0.22 on NHIS and from 0.13 to 0.10 on Medicare. The earlier scores came from a broken generator, so they are not evidence for TabDDPM.

An earlier version of this page blamed the paper's learning rate for the poor samples. That was wrong: the cause was the sampling problem above. The paper's own synthetic data was probably affected too, but it is not available to check.

## Why the NHIS labels are not enough

Two simple rules reproduce 55 of the 56 fraud labels with no false alarms:

- **Wrong Diagnosis:** all 37 claims from male patients with "CYESIS" (pregnancy) in the diagnosis carry this label. Only one other claim does.
- **Phantom Billing:** all 18 of these are in the first 131 rows, and they are exactly the claims there above 10,000. The 25 claims above 10,000 in later rows are all labelled "No Fraud".

So the labels look rule-made, not like confirmed investigations. That is an inference from the data; the dataset's author has not confirmed it. The scores above measure how well a model recovers those rules, not how well it would catch real fraud.

The published file also sets 3,932 billed amounts to 0. Each has a comma in the raw file, such as "9,100.00". After restoring them, 1,537 claims above 10,000 are labelled "No Fraud", against 18 labelled "Phantom Billing". The labels seem to have been assigned after the amounts were lost, so scores fall when the amounts are corrected.

## Limits of the Medicare labels

- "Not fraud" only means "not excluded". Undetected fraud is counted as honest.
- An exclusion can come years after the billing year, and the fraud may not involve Medicare billing at all.
- Reinstated providers are removed from the exclusion list, so some 2016 cases may be missing.
- Yearly totals hide individual claims, so the models see only broad patterns.

## Reproduce

```bash
# NHIS
python restore_amounts.py "cleaned_nhis_with_fraud_types (1).csv" "PROJECT RESEARCH final.csv" restored.csv
python evaluate_model.py "cleaned_nhis_with_fraud_types (1).csv" --output published_amounts.json
python evaluate_model.py restored.csv --output restored_amounts.json

# Medicare: download the 2016 and 2021 "by Provider" files and the OIG list first
python medicare_data.py cms_2016.csv leie.csv 2016 medicare_2016.csv --sample 20000
python medicare_data.py cms_2021.csv leie.csv 2021 medicare_2021.csv
python evaluate_model.py medicare_2016.csv --later-csv medicare_2021.csv --output medicare.json
```

On 4 CPU cores, each NHIS evaluation takes about 10 minutes and the Medicare one about 30. Scores for every split, including precision, recall and ROC-AUC, are in `results/`. The exclusion list is updated monthly, so a newer copy will give slightly different labels.
