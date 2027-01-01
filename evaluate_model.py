"""
Fair evaluation: repeated cross-validation plus a train-on-past test.

Every test claim is real. Synthetic fraud is learned from, and added to, the
training rows of each fold only. Identical claims always stay in the same fold.
The main score is PR-AUC (average precision), because fraud is about 1% of
claims; a random model scores about the fraud rate, not 0.5.

TabNet, Random Forest and XGBoost each see the same splits with no oversampling,
with SMOTE and with TabDDPM. All three use fixed settings; none is tuned.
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

from TabNet_Model import ID_COLUMNS

TARGET = "FRAUD_TYPE"
MODELS = ["TabNet", "Random Forest", "XGBoost"]
OVERSAMPLING = ["none", "SMOTE", "TabDDPM"]
DATE = "DATE OF ENCOUNTER"


def claim_groups(df: pd.DataFrame) -> np.ndarray:
    """Same group number for claims that differ only in Patient ID."""
    features = [c for c in df.columns if c not in (*ID_COLUMNS, TARGET)]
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


def later_split(df: pd.DataFrame, later: pd.DataFrame) -> pd.DataFrame:
    """Train on one table and test on a later one, without providers seen in training."""
    for column in ID_COLUMNS:
        if column in df.columns and column in later.columns:
            later = later[~later[column].isin(df[column])]
    sets = np.full(len(df), "train", dtype=object)
    _hold_out_validation(sets, df, seed=0)
    return pd.concat([df.assign(Set=sets), later.assign(Set="test")], ignore_index=True)


def score(y: np.ndarray, proba: np.ndarray) -> dict:
    flagged = proba >= 0.5
    return {
        "fraud_rate": float(y.mean()),
        "fraud_cases": int(y.sum()),
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged)),
        "fraud_in_top_500": int(y[np.argsort(-proba, kind="stable")[:500]].sum()),
    }


def _fit_predict(model: str, pipeline, arrays: tuple) -> np.ndarray:
    """Train one model on encoded arrays and return test fraud probabilities."""
    x_train, y_train, x_valid, y_valid, x_test, _ = arrays
    if model == "TabNet":
        pipeline._train(x_train, y_train, x_valid, y_valid)
        return pipeline._detector.predict_proba(x_test)[:, 1]
    if model == "Random Forest":
        from sklearn.ensemble import RandomForestClassifier

        classifier = RandomForestClassifier(500, class_weight="balanced", random_state=0)
    else:
        from xgboost import XGBClassifier

        classifier = XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6, random_state=0, n_jobs=1,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        )
    return classifier.fit(x_train, y_train).predict_proba(x_test)[:, 1]


def _smote(pipeline, arrays: tuple) -> tuple:
    """Balance the training rows with SMOTE for mixed numeric and category columns."""
    from imblearn.over_sampling import SMOTENC

    x_train, y_train = SMOTENC(pipeline._cat_idxs, random_state=0).fit_resample(*arrays[:2])
    return (x_train, y_train, *arrays[2:])


def run_split(job: tuple) -> tuple[list[dict], dict]:
    """Score every requested model and oversampling pair on one split."""
    name, df, models, oversampling, generator_params = job
    import torch

    from Fruad_Detection_Pipeline import BlockchainFraudPipeline
    from synthetic_quality import quality_report

    warnings.filterwarnings("ignore")
    results, quality = [], {}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        for method in oversampling:
            torch.set_num_threads(1)
            pipeline = BlockchainFraudPipeline("", augment=False, generator_params=generator_params)
            data = df
            if method == "TabDDPM":
                data = pipeline._augment_training_split(df)
                fraud = df[df[TARGET] == 1]
                quality = {"split": name, **quality_report(
                    fraud[fraud["Set"] == "train"], data.iloc[len(df):], fraud[fraud["Set"] == "test"])}
            arrays = pipeline._prepare_splits(data)
            if method == "SMOTE":
                arrays = _smote(pipeline, arrays)
            for model in models:
                # The quality metrics raise this limit; with several workers
                # that slows training to a crawl.
                torch.set_num_threads(1)
                proba = _fit_predict(model, pipeline, arrays)
                results.append({"split": name, "model": model, "oversampling": method, **score(arrays[-1], proba)})
    return results, quality


def summarise(results: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(results)
    table["test"] = np.where(table["split"].str.startswith("cv"), "cross-validation", table["split"])
    grouped = table.groupby(["test", "model", "oversampling"])
    out = grouped[["pr_auc", "roc_auc", "precision", "recall"]].mean()
    out.insert(1, "pr_auc_min", grouped["pr_auc"].min())
    out.insert(2, "pr_auc_max", grouped["pr_auc"].max())
    return out.round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="evaluation.json")
    parser.add_argument("--generator-epochs", type=int, default=5000)
    parser.add_argument("--generator-lr", type=float, default=2e-3)
    parser.add_argument("--generator-layers", type=int, default=3)
    parser.add_argument("--generator-units", type=int, default=256)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--oversampling", nargs="+", choices=OVERSAMPLING, default=OVERSAMPLING)
    parser.add_argument("--no-date-test", action="store_true")
    parser.add_argument("--later-csv", help="test on this later table instead of splitting by date")
    args = parser.parse_args()

    from TabNet_Model import DataLoader

    df = DataLoader(args.csv_path, TARGET).load()
    splits = list(cross_validation_splits(df, args.folds, args.repeats))
    if args.later_csv:
        splits.append(("later", later_split(df, DataLoader(args.later_csv, TARGET).load())))
    elif not args.no_date_test:
        splits.append(("date", date_split(df)))
    generator_params = {
        "epochs": args.generator_epochs,
        "lr": args.generator_lr,
        "n_layers": args.generator_layers,
        "hidden_units": args.generator_units,
    }
    jobs = [(name, d, args.models, args.oversampling, generator_params) for name, d in splits]

    results, quality = [], []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for split_results, split_quality in pool.map(run_split, jobs):
            results += split_results
            quality += [split_quality] if split_quality else []
            print(f"{split_results[0]['split']} done ({len(results)} scores)", flush=True)
            with open(args.output, "w") as f:
                json.dump({
                    "csv": args.csv_path, "generator": generator_params,
                    "results": results, "synthetic_quality": quality,
                }, f, indent=2)
    print(summarise(results).to_string())
    if quality:
        print("\nSynthetic fraud, mean over splits")
        print(pd.DataFrame(quality).drop(columns="split").mean().round(3).to_string())


if __name__ == "__main__":
    main()
