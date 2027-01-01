"""Checks that synthetic fraud resembles the real fraud without copying it."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NOT_FEATURES = ("Patient ID", "NPI", "FRAUD_TYPE", "Set")


def _comparable(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Dates become day numbers; blanks take the lowest real value, as in the generator."""
    out = pd.DataFrame(index=range(len(df)))
    for col in [c for c in reference.columns if c not in NOT_FEATURES]:
        values, ref = df[col], reference[col]
        if not col.startswith("DATE") and not pd.api.types.is_numeric_dtype(ref):
            out[col] = values.fillna("").astype(str).to_numpy()
            continue
        if col.startswith("DATE"):
            start = pd.Timestamp("2000-01-01")
            values = (pd.to_datetime(values, errors="coerce") - start).dt.days
            ref = (pd.to_datetime(ref, errors="coerce") - start).dt.days
        out[col] = values.astype(float).fillna(ref.min()).to_numpy()
    return out


def _split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return numeric, [c for c in df.columns if c not in numeric]


def nearest_distances(rows: pd.DataFrame, reference: pd.DataFrame) -> np.ndarray:
    """Gower distance (0 = identical, 1 = nothing in common) to the closest reference row."""
    numeric, categorical = _split_columns(reference)
    total = np.zeros((len(rows), len(reference)))
    for col in numeric:
        spread = np.ptp(reference[col].to_numpy()) or 1.0
        gap = np.abs(rows[col].to_numpy()[:, None] - reference[col].to_numpy()[None, :])
        total += np.minimum(gap / spread, 1)
    for col in categorical:
        total += rows[col].to_numpy()[:, None] != reference[col].to_numpy()[None, :]
    return (total / reference.shape[1]).min(axis=1)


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
    numeric, categorical = _split_columns(train)
    sample = AlphaPrecisionBetaRecall(k=5).evaluate(train, syn, discrete_features=categorical)
    distances = nearest_distances(syn, train)
    return {
        "ks": float(np.mean([ks_2samp(train[c], syn[c]).statistic for c in numeric])),
        "coverage": float(np.mean([len(set(train[c]) & set(syn[c])) / train[c].nunique() for c in categorical])),
        "alpha_precision": sample["alphaprecisionbetarecall.precision"],
        "beta_recall": sample["alphaprecisionbetarecall.recall"],
        "exact_copies": float((distances == 0).mean()),
        "repeats": float(syn.duplicated().mean()),
        "synthetic_distance": float(np.median(distances)),
        "unseen_real_distance": float(np.median(nearest_distances(test, train))),
    }
