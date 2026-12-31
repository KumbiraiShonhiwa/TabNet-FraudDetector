"""Checks that synthetic fraud resembles the real fraud without copying it."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC = ["AGE", "Amount Billed", "DATE OF ENCOUNTER", "DATE OF DISCHARGE"]
CATEGORICAL = ["GENDER", "DIAGNOSIS"]


def _comparable(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Dates become day numbers; blanks take the lowest real value, as in the generator."""
    out = pd.DataFrame(index=range(len(df)))
    for col in NUMERIC:
        values, ref = df[col], reference[col]
        if col.startswith("DATE"):
            start = pd.Timestamp("2000-01-01")
            values = (pd.to_datetime(values, errors="coerce") - start).dt.days
            ref = (pd.to_datetime(ref, errors="coerce") - start).dt.days
        out[col] = values.astype(float).fillna(ref.min()).to_numpy()
    for col in CATEGORICAL:
        out[col] = df[col].fillna("").astype(str).to_numpy()
    return out


def nearest_distances(rows: pd.DataFrame, reference: pd.DataFrame) -> np.ndarray:
    """Gower distance (0 = identical, 1 = nothing in common) to the closest reference row."""
    total = np.zeros((len(rows), len(reference)))
    for col in NUMERIC:
        spread = np.ptp(reference[col].to_numpy()) or 1.0
        gap = np.abs(rows[col].to_numpy()[:, None] - reference[col].to_numpy()[None, :])
        total += np.minimum(gap / spread, 1)
    for col in CATEGORICAL:
        total += rows[col].to_numpy()[:, None] != reference[col].to_numpy()[None, :]
    return (total / len(NUMERIC + CATEGORICAL)).min(axis=1)


def quality_report(train_fraud: pd.DataFrame, synthetic: pd.DataFrame, test_fraud: pd.DataFrame) -> dict:
    """
    ks                  : mean Kolmogorov-Smirnov distance, 0 = same distributions
    coverage            : mean share of real categories that appear in the synthetic rows
    alpha_precision     : how typical the synthetic rows are, 1 = best
    beta_recall         : how much of the real variety they cover, 1 = best
    exact_copies        : share of synthetic rows identical to a real training row
    repeats             : share of synthetic rows that repeat an earlier synthetic row
    synthetic_distance  : median distance from a synthetic row to its closest training row
    unseen_real_distance: the same for real test fraud. If synthetic rows are much
                          closer than this, they are near-copies
    """
    from synthyverse.evaluation import AlphaPrecisionBetaRecall

    train = _comparable(train_fraud, train_fraud)
    syn = _comparable(synthetic, train_fraud)
    test = _comparable(test_fraud, train_fraud)
    sample = AlphaPrecisionBetaRecall(k=5).evaluate(train, syn, discrete_features=CATEGORICAL)
    distances = nearest_distances(syn, train)
    return {
        "ks": float(np.mean([ks_2samp(train[c], syn[c]).statistic for c in NUMERIC])),
        "coverage": float(np.mean([len(set(train[c]) & set(syn[c])) / train[c].nunique() for c in CATEGORICAL])),
        "alpha_precision": sample["alphaprecisionbetarecall.precision"],
        "beta_recall": sample["alphaprecisionbetarecall.recall"],
        "exact_copies": float((distances == 0).mean()),
        "repeats": float(syn.duplicated().mean()),
        "synthetic_distance": float(np.median(distances)),
        "unseen_real_distance": float(np.median(nearest_distances(test, train))),
    }
