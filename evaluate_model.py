"""
Fair evaluation: repeated cross-validation plus a train-on-past test.

Every test claim is real. Synthetic fraud is learned from, and added to, the
training rows of each fold only. Identical claims always stay in the same fold.
The main score is PR-AUC (average precision), because fraud is about 1% of
claims; a random model scores about the fraud rate, not 0.5.
"""

import argparse
import contextlib
import io
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

TARGET = "FRAUD_TYPE"
DATE = "DATE OF ENCOUNTER"


def claim_groups(df: pd.DataFrame) -> np.ndarray:
    """Same group number for claims that differ only in Patient ID."""
    features = [c for c in df.columns if c not in ("Patient ID", TARGET)]
    return df.groupby(features, dropna=False, sort=False).ngroup().to_numpy()


def _hold_out_validation(sets: np.ndarray, df: pd.DataFrame, seed: int) -> None:
    """Move about a sixth of the training rows to validation, in place."""
    train = np.flatnonzero(sets == "train")
    part = df.iloc[train]
    folds = StratifiedGroupKFold(6, shuffle=True, random_state=seed)
    _, valid = next(folds.split(part, part[TARGET], claim_groups(part)))
    sets[train[valid]] = "valid"


def cross_validation_splits(df: pd.DataFrame, folds: int, repeats: int):
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=repeat)
        for fold, (_, test) in enumerate(splitter.split(df, df[TARGET], claim_groups(df))):
            sets = np.full(len(df), "train", dtype=object)
            sets[test] = "test"
            _hold_out_validation(sets, df, seed=repeat)
            yield f"cv-{repeat}-{fold}", df.assign(Set=sets)


def date_split(df: pd.DataFrame, train_share: float = 0.7) -> pd.DataFrame:
    """Train on the earliest claims and test on later ones; undated claims are left out."""
    dates = pd.to_datetime(df[DATE], errors="coerce")
    df, dates = df[dates.notna()].reset_index(drop=True), dates.dropna().reset_index(drop=True)
    sets = np.where(dates <= dates.quantile(train_share), "train", "test").astype(object)
    _hold_out_validation(sets, df, seed=0)
    return df.assign(Set=sets)


def score(y: np.ndarray, proba: np.ndarray) -> dict:
    flagged = proba >= 0.5
    return {
        "fraud_rate": float(y.mean()),
        "fraud_cases": int(y.sum()),
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged)),
    }


def run_split(job: tuple) -> dict:
    name, df, augment, generator_params = job
    import torch

    from Fruad_Detection_Pipeline import BlockchainFraudPipeline

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        pipeline = BlockchainFraudPipeline("", augment=augment, generator_params=generator_params)
        x_train, y_train, x_valid, y_valid, x_test, y_test = pipeline._prepare_splits(df)
        pipeline._train(x_train, y_train, x_valid, y_valid)
        proba = pipeline._detector.predict_proba(x_test)[:, 1]
    return {"split": name, "synthetic_fraud": augment, **score(y_test, proba)}


def summarise(results: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(results)
    table["test"] = np.where(table["split"] == "date", "date", "cross-validation")
    metrics = ["pr_auc", "roc_auc", "precision", "recall"]
    return table.groupby(["test", "synthetic_fraud"])[metrics].agg(["mean", "min", "max"]).round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="evaluation.json")
    parser.add_argument("--generator-epochs", type=int, default=5000)
    parser.add_argument("--generator-layers", type=int, default=3)
    parser.add_argument("--generator-units", type=int, default=256)
    parser.add_argument("--only-augmented", action="store_true")
    parser.add_argument("--no-date-test", action="store_true")
    args = parser.parse_args()

    from TabNet_Model import DataLoader

    df = DataLoader(args.csv_path, TARGET).load()
    splits = list(cross_validation_splits(df, args.folds, args.repeats))
    if not args.no_date_test:
        splits.append(("date", date_split(df)))
    generator_params = {
        "epochs": args.generator_epochs,
        "n_layers": args.generator_layers,
        "hidden_units": args.generator_units,
    }
    options = [True] if args.only_augmented else [True, False]
    jobs = [(name, d, augment, generator_params) for augment in options for name, d in splits]

    results = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for result in pool.map(run_split, jobs):
            results.append(result)
            print(json.dumps(result), flush=True)
            with open(args.output, "w") as f:
                json.dump({"csv": args.csv_path, "generator": generator_params, "results": results}, f, indent=2)
    print(summarise(results).to_string())


if __name__ == "__main__":
    main()
