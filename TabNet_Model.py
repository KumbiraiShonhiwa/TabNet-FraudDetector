"""
Fraud Detection Pipeline using TabNet
======================================
Refactored into an OOP architecture with clear separation of concerns:
  - DataLoader:       Loads and validates raw CSV data.
  - DataSplitter:     Handles train/valid/test splitting.
  - FeatureEncoder:   Encodes categorical/numerical features.
  - FraudDetector:    Wraps TabNet training, evaluation, persistence.
  - ModelExplainer:   SHAP and LIME explainability utilities.
  - FraudPipeline:    Orchestrates the end-to-end workflow.
"""

import argparse
import os
import numpy as np
import pandas as pd
import scipy.sparse
import torch
import shap
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.augmentations import ClassificationSMOTE
from lime.lime_tabular import LimeTabularExplainer

np.random.seed(0)


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    """Responsible for reading and surface-level validation of raw CSV data."""

    def __init__(self, filepath: str, target_column: str):
        self.filepath = filepath
        self.target_column = target_column

    def load(self) -> pd.DataFrame:
        """Load CSV from disk and return a DataFrame."""
        df = pd.read_csv(self.filepath)
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in dataset.")
        return clean_claims(df, self.target_column)


# Dirty values found in the dataset's GENDER column.
GENDER_NORM = {"f": "F", "F": "F", "m": "M", "M": "M"}
NOT_FRAUD_LABELS = {"no fraud", "not fraud", "non-fraud", "legitimate", "0"}


def clean_claims(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """
    Normalise raw claims so real and synthetic rows share one format.

    Text fraud labels become 0 (legitimate) or 1 (any fraud category), and
    GENDER becomes M / F / Unknown. Rows without a label are dropped.
    """
    df = df.dropna(subset=[target_column]).reset_index(drop=True)
    if not pd.api.types.is_numeric_dtype(df[target_column]):
        labels = df[target_column].astype(str).str.strip().str.lower()
        df[target_column] = (~labels.isin(NOT_FRAUD_LABELS)).astype(int)
    else:
        df[target_column] = (df[target_column] != 0).astype(int)
    if "GENDER" in df.columns:
        df["GENDER"] = (
            df["GENDER"].astype(str).str.strip().map(GENDER_NORM).fillna("Unknown")
        )
    return df


# ---------------------------------------------------------------------------
# DataSplitter
# ---------------------------------------------------------------------------

class DataSplitter:
    """
    Assigns each row a 'Set' label (train / valid / test).
    Skipped if the column already exists with three unique values.
    """

    SET_COLUMN = "Set"
    SPLITS = {"train": 0.70, "valid": 0.15, "test": 0.15}

    def __init__(self, target_column: str, random_state: int = 0):
        self.target_column = target_column
        self.random_state = random_state

    def split(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add a 'Set' column to *df* in-place and return it."""
        if self._already_split(df):
            return df

        train_idx, temp_idx = train_test_split(
            df.index,
            test_size=0.30,
            stratify=df[self.target_column],
            random_state=self.random_state,
        )
        valid_idx, test_idx = train_test_split(
            temp_idx,
            test_size=0.50,
            stratify=df.loc[temp_idx, self.target_column],
            random_state=self.random_state,
        )

        df.loc[train_idx, self.SET_COLUMN] = "train"
        df.loc[valid_idx, self.SET_COLUMN] = "valid"
        df.loc[test_idx, self.SET_COLUMN] = "test"
        return df

    def _already_split(self, df: pd.DataFrame) -> bool:
        return (
            self.SET_COLUMN in df.columns
            and df[self.SET_COLUMN].nunique() == 3
        )

    @staticmethod
    def get_indices(df: pd.DataFrame, split: str) -> pd.Index:
        return df[df["Set"] == split].index


# ---------------------------------------------------------------------------
# FeatureEncoder
# ---------------------------------------------------------------------------

class FeatureEncoder:
    """
    Label-encodes categorical columns and fills missing values.
    Tracks which columns are categorical and their cardinalities for TabNet.
    """

    CARDINALITY_THRESHOLD = 200
    FILL_VALUE_NUMERIC = -999

    def __init__(self, target_column: str, unused_columns: list[str]):
        self.target_column = target_column
        self.unused_columns = unused_columns
        self.categorical_columns: list[str] = []
        self.categorical_dims: dict[str, int] = {}
        self._label_encoders: dict[str, LabelEncoder] = {}

    def fit_transform(self, df: pd.DataFrame, train_indices: pd.Index) -> pd.DataFrame:
        """Encode all features and the target column in-place."""
        nunique = df.nunique()
        for col in df.columns:
            if col in self.unused_columns or col == self.target_column:
                continue

            is_numeric = pd.api.types.is_numeric_dtype(df[col])
            if not is_numeric or nunique[col] < self.CARDINALITY_THRESHOLD:
                df = self._encode_categorical(df, col, is_numeric)
            else:
                df = self._fill_numeric(df, col, train_indices)

        df = self._encode_target(df)
        return df

    def _encode_categorical(self, df: pd.DataFrame, col: str, is_numeric: bool) -> pd.DataFrame:
        le = LabelEncoder()
        if not is_numeric:
            col_data = df[col].fillna("").astype(str)
        else:
            col_data = df[col].fillna(self.FILL_VALUE_NUMERIC).astype(str)

        df[col] = le.fit_transform(col_data)
        self._label_encoders[col] = le
        self.categorical_columns.append(col)
        self.categorical_dims[col] = len(le.classes_)
        print(f"  [encode] {col}: {df[col].nunique()} classes")
        return df

    def _fill_numeric(self, df: pd.DataFrame, col: str, train_indices: pd.Index) -> pd.DataFrame:
        train_mean = df.loc[train_indices, col].mean()
        df[col] = df[col].fillna(train_mean)
        return df

    def _encode_target(self, df: pd.DataFrame) -> pd.DataFrame:
        target = self.target_column
        if not pd.api.types.is_numeric_dtype(df[target]):
            df[target] = df[target].fillna("0").astype(str)
            df[target] = LabelEncoder().fit_transform(df[target])
        else:
            df[target] = df[target].fillna(0).astype(int)
        df[target] = df[target].astype(int)
        return df

    def get_feature_list(self, df: pd.DataFrame) -> list[str]:
        return [
            col for col in df.columns
            if col not in self.unused_columns + [self.target_column]
        ]
        

    def get_tabnet_cat_params(self, features: list[str]) -> tuple[list[int], list[int]]:
        """Return (cat_idxs, cat_dims) aligned to the given feature list."""
        cat_idxs = [i for i, f in enumerate(features) if f in self.categorical_columns]
        cat_dims = [self.categorical_dims[f] for f in features if f in self.categorical_columns]
        return cat_idxs, cat_dims


# ---------------------------------------------------------------------------
# FraudDetector
# ---------------------------------------------------------------------------

class FraudDetector:
    """
    Wraps a TabNetClassifier: training, warm-start reproducibility checks,
    evaluation, persistence, and prediction.
    """

    DEFAULT_TABNET_PARAMS = {
        "cat_emb_dim": 2,
        "optimizer_fn": torch.optim.Adam,
        "optimizer_params": {"lr": 2e-2},
        "scheduler_params": {"step_size": 50, "gamma": 0.9},
        "scheduler_fn": torch.optim.lr_scheduler.StepLR,
        "mask_type": "entmax",
    }

    def __init__(self, cat_idxs: list[int], cat_dims: list[int], max_epochs: int = 50):
        self.max_epochs = max_epochs if not os.getenv("CI", False) else 2
        self.augmentation = ClassificationSMOTE(p=0.2)

        params = {**self.DEFAULT_TABNET_PARAMS, "cat_idxs": cat_idxs, "cat_dims": cat_dims}
        self.model = TabNetClassifier(**params)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
        use_sparse: bool = False,
    ) -> None:
        """Train on (optionally sparse) data with early stopping on AUC."""
        X_tr = scipy.sparse.csr_matrix(x_train) if use_sparse else x_train
        X_va = scipy.sparse.csr_matrix(x_valid) if use_sparse else x_valid

        self.model.fit(
            X_train=X_tr, y_train=y_train,
            eval_set=[(X_tr, y_train), (X_va, y_valid)],
            eval_name=["train", "valid"],
            eval_metric=["auc"],
            max_epochs=self.max_epochs,
            patience=20,
            batch_size=1024,
            virtual_batch_size=128,
            num_workers=0,
            weights=1,
            drop_last=False,
            augmentations=self.augmentation,
            compute_importance=True,
        )

    def verify_reproducibility(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
        compute_importance: bool = False,
    ) -> None:
        """
        Train the model twice and assert identical validation AUC histories,
        confirming that warm_start=False behaviour is deterministic.
        """
        histories = []
        for _ in range(2):
            self.model.fit(
                X_train=x_train, y_train=y_train,
                eval_set=[(x_train, y_train), (x_valid, y_valid)],
                eval_name=["train", "valid"],
                eval_metric=["auc"],
                max_epochs=self.max_epochs,
                patience=20,
                batch_size=1024,
                virtual_batch_size=128,
                num_workers=0,
                weights=1,
                drop_last=False,
                augmentations=self.augmentation,
                compute_importance=compute_importance,
            )
            histories.append(self.model.history["valid_auc"])

        assert np.all(np.array(histories[0]) == np.array(histories[1])), (
            "Reproducibility check failed: AUC histories differ between runs."
        )
        print(f"  [check] Reproducibility OK (compute_importance={compute_importance})")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, x: np.ndarray, y: np.ndarray, split_name: str = "test") -> float:
        """Return ROC-AUC for the given split and print a summary."""
        proba = self.predict_proba(x)
        auc = roc_auc_score(y_score=proba[:, 1], y_true=y)
        print(f"  [eval] AUC on {split_name}: {auc:.4f}")
        return auc

    def classification_summary(self, x: np.ndarray, y: np.ndarray) -> None:
        """Print classification report and confusion matrix."""
        preds = self.model.predict(x)
        print("Classification Report:\n", classification_report(y, preds))
        print("Confusion Matrix:\n", confusion_matrix(y, preds))

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)
    
    # ------------------------------------------------------------------
    # Intrinsic feature importance (TabNet's built-in)
    # ------------------------------------------------------------------
    
    def compute_feature_importance(self) -> np.ndarray:
        """Compute and return feature importance scores using TabNet's built-in method."""
        importance = self.model.feature_importances_
        print("Feature importance computed.")
        print("  [importance] Sample scores:", importance)
        return importance
    
    def plot_feature_importance(self, feature_names: list[str], importance_scores: np.ndarray) -> None:
        """Plot feature importance scores as a bar chart."""
        plt.figure(figsize=(10, 6))
        plt.barh(feature_names, importance_scores)
        plt.xlabel("Importance Score")
        plt.title("TabNet Feature Importance")
        plt.gca().invert_yaxis()  # Highest importance at the top
        plt.show()
        
    def compute_and_plot_importance(self, feature_names: list[str]) -> None:
        """Convenience method to compute and plot feature importance."""
        importance_scores = self.compute_feature_importance()
        self.plot_feature_importance(feature_names, importance_scores)
    
    def explain_with_tabnet_importance(self, x_test:np.ndarray) -> None:
        explainations,masks = self.model.explain(x_test.reshape(1, -1))
        print("TabNet intrinsic feature importance for the instance:", explainations)
        return explainations

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    

    def save(self, path: str) -> str:
        """Save model weights; returns the resolved filepath."""
        saved = self.model.save_model(path)
        print(f"  [save] Model saved → {saved}")
        return saved

    def load(self, path: str) -> "FraudDetector":
        """Load weights into a fresh TabNetClassifier and return self."""
        self.model = TabNetClassifier()
        self.model.load_model(path)
        print(f"  [load] Model loaded ← {path}")
        return self

    # ------------------------------------------------------------------
    # History plots
    # ------------------------------------------------------------------

    def plot_training_history(self) -> None:
        """Render loss, AUC, and learning-rate curves."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        axes[0].plot(self.model.history["loss"])
        axes[0].set_title("Loss")

        axes[1].plot(self.model.history["train_auc"], label="train")
        axes[1].plot(self.model.history["valid_auc"], label="valid")
        axes[1].set_title("AUC")
        axes[1].legend()

        axes[2].plot(self.model.history["lr"])
        axes[2].set_title("Learning Rate")

        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# ModelExplainer
# ---------------------------------------------------------------------------

class ModelExplainer:
    """
    Produces SHAP and LIME explanations for a trained FraudDetector.
    """

    def __init__(self, detector: FraudDetector, features: list[str]):
        self.detector = detector
        self.features = features
        self._shap_explainer: shap.KernelExplainer | None = None
        self._shap_values: np.ndarray | None = None
        self._shap_explanation: shap.Explanation | None = None

    # ------------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------------

    def compute_shap(self, x_background: np.ndarray, x_explain: np.ndarray) -> None:
        """Compute SHAP values using a KernelExplainer."""
        self._shap_explainer = shap.KernelExplainer(
            self.detector.predict_proba, x_background
        )
        self._shap_values = self._shap_explainer.shap_values(x_explain)

        # Build Explanation object for class 1 (Fraud)
        self._shap_explanation = shap.Explanation(
            values=self._shap_values[:, :, 1],
            data=x_explain,
            feature_names=self.features,
        )

    def plot_shap_beeswarm(self) -> None:
        self._require_shap()
        shap.plots.beeswarm(self._shap_explanation)

    def plot_shap_bar(self) -> None:
        self._require_shap()
        shap.plots.bar(self._shap_explanation)

    def plot_shap_heatmap(self) -> None:
        self._require_shap()
        shap.plots.heatmap(self._shap_explanation)

    def plot_shap_violin(self) -> None:
        self._require_shap()
        shap.plots.violin(self._shap_explanation)

    def plot_shap_decision(self, instance_index: int = 0) -> None:
        self._require_shap()
        shap.decision_plot(
            self._shap_explainer.expected_value[1],
            self._shap_values[instance_index, :, 1],
            features=self._shap_explanation.data[instance_index],
            feature_names=self.features,
        )

    # ------------------------------------------------------------------
    # LIME
    # ------------------------------------------------------------------

    def explain_with_lime(
        self,
        x_train: np.ndarray,
        x_test: np.ndarray,
        instance_index: int = 0,
        num_features: int = 7,
    ) -> None:
        """Fit a LIME explainer and display a pyplot figure for one instance."""
        lime_explainer = LimeTabularExplainer(
            x_train,
            feature_names=self.features,
            class_names=["No Fraud", "Fraud"],
            discretize_continuous=True,
            mode="classification",
        )
        explanation = lime_explainer.explain_instance(
            x_test[instance_index],
            self.detector.predict_proba,
            num_features=num_features,
        )
        explanation.as_pyplot_figure()
        plt.show()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_shap(self) -> None:
        if self._shap_explanation is None:
            raise RuntimeError("Call compute_shap() before plotting SHAP visuals.")


# ---------------------------------------------------------------------------
# FraudPipeline
# ---------------------------------------------------------------------------

class FraudPipeline:
    """
    Orchestrates the full end-to-end fraud-detection workflow:
      1. Load data          (DataLoader)
      2. Split data         (DataSplitter)
      3. Encode features    (FeatureEncoder)
      4. Train model        (FraudDetector)
      5. Evaluate & explain (FraudDetector + ModelExplainer)
    """

    DATASET_NAME = "fraud_dataset"
    SAVE_PATH = "./tabnet_model_test_1"

    def __init__(self, csv_path: str, target_column: str = "FRAUD_TYPE"):
        self.csv_path = csv_path
        self.target_column = target_column

    def run(self) -> None:
        # 1. Load
        print("[1/5] Loading data …")
        loader = DataLoader(self.csv_path, self.target_column)
        df = loader.load()

        # 2. Split
        print("[2/5] Splitting data …")
        splitter = DataSplitter(self.target_column)
        df = splitter.split(df)
        train_idx = DataSplitter.get_indices(df, "train")
        valid_idx = DataSplitter.get_indices(df, "valid")
        test_idx  = DataSplitter.get_indices(df, "test")

        # 3. Encode
        print("[3/5] Encoding features …")
        encoder = FeatureEncoder(
            target_column=self.target_column,
            unused_columns=["Set"],
        )
        df = encoder.fit_transform(df, train_idx)
        features = encoder.get_feature_list(df)
        print(f"  [features] Using {len(features)} features: {features}")
        cat_idxs, cat_dims = encoder.get_tabnet_cat_params(features)

        x_train = df[features].values[train_idx]
        y_train = df[self.target_column].values[train_idx]
        x_valid = df[features].values[valid_idx]
        y_valid = df[self.target_column].values[valid_idx]
        x_test  = df[features].values[test_idx]
        y_test  = df[self.target_column].values[test_idx]

        # 4. Train
        print("[4/5] Training …")
        detector = FraudDetector(cat_idxs=cat_idxs, cat_dims=cat_dims)

        # Initial sparse-matrix fit
        detector.fit(x_train, y_train, x_valid, y_valid, use_sparse=True)

        # Reproducibility checks (warm_start=False verification)
        detector.verify_reproducibility(x_train, y_train, x_valid, y_valid, compute_importance=False)
        detector.verify_reproducibility(x_train, y_train, x_valid, y_valid, compute_importance=True)

        # 5. Evaluate
        print("[5/5] Evaluating …")
        detector.plot_training_history()

        valid_auc = detector.evaluate(x_valid, y_valid, split_name="valid")
        test_auc  = detector.evaluate(x_test,  y_test,  split_name="test")
        print(f"BEST VALID SCORE FOR {self.DATASET_NAME}: {valid_auc:.4f}")
        print(f"FINAL TEST SCORE FOR {self.DATASET_NAME}: {test_auc:.4f}")

        detector.classification_summary(x_test, y_test)

        # Save & reload
        saved_path = detector.save(self.SAVE_PATH)
        loaded_detector = FraudDetector(cat_idxs=[], cat_dims=[]).load(saved_path)

        loaded_auc = loaded_detector.evaluate(x_test, y_test, split_name="test (loaded)")
        print(f"FINAL TEST SCORE FOR {self.DATASET_NAME} (loaded): {loaded_auc:.4f}")
        assert test_auc == loaded_auc, "AUC mismatch after save/load!"

        # Explainability
        print("[explain] Running SHAP and LIME …")
        explainer = ModelExplainer(detector, features)
        explainer.compute_shap(x_train[:100], x_test[:100])
        explainer.plot_shap_beeswarm()
        explainer.plot_shap_bar()
        explainer.plot_shap_heatmap()
        explainer.plot_shap_violin()
        explainer.plot_shap_decision(instance_index=0)
        explainer.explain_with_lime(x_train, x_test, instance_index=0)

        print("Pipeline complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and explain TabNet on a claims CSV.")
    parser.add_argument("csv_path")
    parser.add_argument("--target", default="FRAUD_TYPE")
    args = parser.parse_args()
    pipeline = FraudPipeline(csv_path=args.csv_path, target_column=args.target)
    pipeline.run()
