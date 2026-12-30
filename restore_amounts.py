"""
Restore billed amounts that were lost in the cleaned NHIS file.

The Kaggle download has a cleaned file (4,388 claims) and the raw file behind
its last 4,000 rows, "PROJECT RESEARCH final.csv". Every raw amount with a comma
in it, such as "9,100.00", became 0 in the cleaned file. This puts them back.

The fraud labels are left alone. They seem to have been assigned after the
amounts were lost, so many large restored amounts are labelled "No Fraud".
"""

import argparse

import pandas as pd


def restore_amounts(cleaned: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.rename(columns=str.strip)
    amounts = pd.to_numeric(
        raw["AMOUNT"].astype(str).str.replace(",", "").str.strip(), errors="coerce"
    ).to_numpy()

    out = cleaned.copy()
    offset = len(out) - len(raw)
    if offset < 0:
        raise ValueError("The raw file has more rows than the cleaned file.")
    current = out["Amount Billed"].to_numpy(dtype=float, copy=True)
    tail = current[offset:]
    if not (tail[tail > 0] == amounts[tail > 0]).all():
        raise ValueError("The two files do not line up row by row.")
    lost = (tail == 0) & (amounts > 0)
    tail[lost] = amounts[lost]
    out["Amount Billed"] = current
    print(f"Restored {lost.sum():,} amounts")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Restore billed amounts lost in the cleaned file.")
    parser.add_argument("cleaned_csv")
    parser.add_argument("raw_csv")
    parser.add_argument("output_csv")
    args = parser.parse_args()
    restore_amounts(pd.read_csv(args.cleaned_csv), pd.read_csv(args.raw_csv)).to_csv(
        args.output_csv, index=False
    )
