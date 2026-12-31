"""
Write a small, made-up claims CSV with the same columns as the NHIS dataset.

It exists so the pipeline can be run and tested without the Kaggle download.
The fraud pattern (higher bills) is invented, so scores on it mean nothing.
"""

import argparse

import numpy as np
import pandas as pd


def make_claims(n_rows: int = 1500, fraud_rate: float = 0.04, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fraud = np.zeros(n_rows, dtype=int)
    fraud[: round(n_rows * fraud_rate)] = 1
    rng.shuffle(fraud)
    start = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 700, n_rows), unit="D")
    end = start + pd.to_timedelta(rng.integers(0, 9, n_rows), unit="D")
    return pd.DataFrame({
        "Patient ID": np.arange(1, n_rows + 1),
        "AGE": rng.integers(0, 90, n_rows),
        "GENDER": rng.choice(["M", "F", "m", "FF"], n_rows, p=[0.45, 0.45, 0.05, 0.05]),
        "DATE OF ENCOUNTER": start.strftime("%Y-%m-%d"),
        "DATE OF DISCHARGE": end.strftime("%Y-%m-%d"),
        "Amount Billed": (rng.lognormal(7, 0.6, n_rows) * (1 + 2 * fraud)).round(),
        "DIAGNOSIS": rng.choice([f"DIAG-{i:03d}" for i in range(250)], n_rows),
        "FRAUD_TYPE": fraud,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default="sample_claims.csv")
    parser.add_argument("--rows", type=int, default=1500)
    args = parser.parse_args()
    make_claims(args.rows).to_csv(args.output, index=False)
    print(f"Wrote {args.rows} made-up claims to {args.output}")
