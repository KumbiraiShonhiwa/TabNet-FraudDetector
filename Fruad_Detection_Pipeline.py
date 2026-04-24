"""
fraud_pipeline_with_blockchain.py
==================================
A single class — BlockchainFraudPipeline — that integrates:

  1. Model training      (TabNet via FraudDetector)
  2. Explanation         (SHAP KernelExplainer + LIME LimeTabularExplainer)
  3. Blockchain logging  (FraudBlockchain, one block per prediction)

Responsibilities are split across focused private methods so each
concern stays isolated and easy to swap out independently.

Pipeline flow
-------------
  pipeline = BlockchainFraudPipeline(csv_path="...", version="1.0.0")
  pipeline.run(n_explain=50)          # trains, explains, logs
  pipeline.chain.print_chain()        # inspect the chain
  pipeline.chain.save("chain.json")   # persist
"""

from __future__ import annotations

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

# ---------------------------------------------------------------------------
# Local modules (same package)
# ---------------------------------------------------------------------------
from TabNet_Model import (
    DataLoader,
    DataSplitter,
    FeatureEncoder,
    FraudDetector,
)
from Simualated_Blockchain import FraudBlockchain


# ---------------------------------------------------------------------------
# BlockchainFraudPipeline
# ---------------------------------------------------------------------------

class BlockchainFraudPipeline:
    """
    End-to-end fraud-detection pipeline with blockchain audit logging.

    Each call to run() will:
      1. _load_and_prepare  — load CSV, split, encode features
      2. _train             — fit TabNet on train split, validate on valid split
      3. _build_explainers  — create SHAP KernelExplainer + LIME LimeTabularExplainer
      4. _log_predictions   — for every instance in x_explain: compute SHAP + LIME, then append a block to the chain

    Parameters
    ----------
    csv_path      : path to the cleaned, balanced CSV dataset
    target_column : label column name (default "FRAUD_TYPE")
    model_name    : displayed in every block's ModelMetadata
    version       : semantic version string displayed in every block
    shap_background_n : how many training rows to use as SHAP background
    """

    CLASS_NAMES = ["No Fraud", "Fraud"]

    def __init__(
        self,
        csv_path: str,
        target_column: str = "FRAUD_TYPE",
        model_name: str = "TabNet-FraudDetector",
        version: str = "1.0.0",
        shap_background_n: int = 100,
    ) -> None:
        self.csv_path = csv_path
        self.target_column = target_column
        self.model_name = model_name
        self.version = version
        self.shap_background_n = shap_background_n

        # Populated during run()
        self.chain: FraudBlockchain | None = None
        self._detector: FraudDetector | None = None
        self._features: list[str] | None = None
        self._shap_explainer: shap.KernelExplainer | None = None
        self._lime_explainer: LimeTabularExplainer | None = None
        self.model_feature_importance: np.ndarray | None = None

    # -----------------------------------------------------------------------
    # Public entry point
    # -----------------------------------------------------------------------

    def run(self, n_explain: int = 50, num_lime_features: int = 7) -> FraudBlockchain:
        """
        Execute the full pipeline and return the populated blockchain.

        Parameters
        ----------
        n_explain        : number of test-set instances to log into the chain
        num_lime_features: number of features to include in each LIME explanation
        """
        # 1. Data
        print("\n[1/4] Loading and preparing data …")
        x_train, y_train, x_valid, y_valid, x_test, y_test = self._load_and_prepare()

        # 2. Model
        print("\n[2/4] Training model …")
        self._train(x_train, y_train, x_valid, y_valid)

        # 3. Explainers
        print("\n[3/4] Building SHAP and LIME explainers …")
        self._build_explainers(x_train)

        # 4. Blockchain
        print(f"\n[4/4] Logging {n_explain} predictions to blockchain …")
        self.chain = FraudBlockchain(self.model_name, self.version)
        self._log_predictions(
            x_test[:n_explain],
            num_lime_features=num_lime_features,
        )

        print(f"\n✓  Pipeline complete — {len(self.chain)} blocks recorded.")
        return self.chain

    # -----------------------------------------------------------------------
    # Step 1 — Data loading and preparation
    # -----------------------------------------------------------------------

    def _load_and_prepare(
        self,
    ) -> tuple[
        np.ndarray, np.ndarray,   # x_train, y_train
        np.ndarray, np.ndarray,   # x_valid, y_valid
        np.ndarray, np.ndarray,   # x_test,  y_test
    ]:
        """Load CSV → split → encode → return NumPy arrays for each split."""
        # Load
        df = DataLoader(self.csv_path, self.target_column).load()

        # Split
        splitter = DataSplitter(self.target_column)
        df = splitter.split(df)
        train_idx = DataSplitter.get_indices(df, "train")
        valid_idx = DataSplitter.get_indices(df, "valid")
        test_idx = DataSplitter.get_indices(df, "test")

        # Encode
        encoder = FeatureEncoder(
            target_column=self.target_column,
            unused_columns=["Set"],
        )
        df = encoder.fit_transform(df, train_idx)

        self._features = encoder.get_feature_list(df)
        self._cat_idxs, self._cat_dims = encoder.get_tabnet_cat_params(
            self._features)

        def split_arrays(idx: np.ndarray):
            X = df[self._features].values[idx]
            y = df[self.target_column].values[idx]
            return X, y

        x_train, y_train = split_arrays(train_idx)
        x_valid, y_valid = split_arrays(valid_idx)
        x_test,  y_test = split_arrays(test_idx)

        print(
            f"  Splits — train: {len(x_train)}, valid: {len(x_valid)}, test: {len(x_test)}")
        print(f"  Features ({len(self._features)}): {self._features}")
        return x_train, y_train, x_valid, y_valid, x_test, y_test

    # -----------------------------------------------------------------------
    # Step 2 — Model training
    # -----------------------------------------------------------------------

    def _train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
    ) -> None:
        """Initialise and fit a FraudDetector on the training split."""
        self._detector = FraudDetector(
            cat_idxs=self._cat_idxs,
            cat_dims=self._cat_dims,
        )
        self._detector.fit(x_train, y_train, x_valid, y_valid, use_sparse=True)

        valid_auc = self._detector.evaluate(
            x_valid, y_valid, split_name="valid")
        print(f"  Validation AUC: {valid_auc:.4f}")

    # -----------------------------------------------------------------------
    # Step 3 — Build explainers (SHAP + LIME)
    # -----------------------------------------------------------------------

    def _build_explainers(self, x_train: np.ndarray) -> None:
        """
        Fit a SHAP KernelExplainer and a LIME LimeTabularExplainer on the
        training data so they are ready for per-instance explanations.

        Both explainers are stored as instance attributes and reused for
        every block logged in step 4.
        """
        background = shap.sample(
            x_train, self.shap_background_n, random_state=0)

        self._shap_explainer = shap.KernelExplainer(
            self._detector.predict_proba,
            background,
        )
        print(
            f"  SHAP: KernelExplainer ready (background n={self.shap_background_n})")

        self._lime_explainer = LimeTabularExplainer(
            x_train,
            feature_names=self._features,
            class_names=self.CLASS_NAMES,
            discretize_continuous=True,
            mode="classification",
        )
        print("  LIME: LimeTabularExplainer ready")

    def compute_model_feature_importance(self) -> None:
        """Compute and store model feature importance using TabNet's built-in method."""
        if self._detector is None:
            raise ValueError(
                "Model must be trained before computing feature importance.")
        self.model_feature_importance = self._detector.compute_feature_importance()
        print("  Model feature importance computed and stored in pipeline.")

    # -----------------------------------------------------------------------
    # Step 4 — Log predictions to the blockchain
    # -----------------------------------------------------------------------

    def _log_predictions(
        self,
        instances: np.ndarray,
        num_lime_features: int,
    ) -> None:
        """
        For each row in *instances*:
          a. Compute SHAP values          (_explain_shap)
          b. Compute LIME explanation     (_explain_lime)
          c. Append a block to the chain  (FraudBlockchain.add_prediction_block)
        """
        self.compute_model_feature_importance(
        )  # Compute model feature importance once before the loop
        for i, instance in enumerate(instances):
            shap_values = self._explain_shap(instance)
            lime_exp = self._explain_lime(instance, num_lime_features)
            instance_importance = self._explain_instance_feature_importance(
                instance)

            self.chain.add_prediction_block(
                instance=instance,
                features=self._features,
                detector=self._detector,
                shap_values=shap_values,
                shap_explainer=self._shap_explainer,
                lime_explainer=None,          # we pass the resolved record directly below
                model_feature_importance=self.model_feature_importance,
                instance_feature_importance=instance_importance,
                num_lime_features=num_lime_features,
            )

            # Overwrite the LIME record that add_prediction_block left empty
            # (since we already called LIME above for efficiency — one call per instance)
            block = self.chain.get_block(i)
            block.lime = lime_exp
            # Recompute hash so block integrity is maintained after the update
            block.hash = block._compute_hash()
            # Repair the next block's previous_hash if it already exists
            if i + 1 < len(self.chain):
                self.chain.get_block(i + 1).previous_hash = block.hash

            if (i + 1) % 10 == 0 or i == len(instances) - 1:
                print(f"  Logged block {i + 1}/{len(instances)}")

    # -----------------------------------------------------------------------
    # Per-instance explanation helpers
    # -----------------------------------------------------------------------

    def _explain_shap(self, instance: np.ndarray) -> np.ndarray:
        """
        Return SHAP values for a single instance.
        Shape: (1, n_features, n_classes) — compatible with FraudBlockchain._build_shap.
        """
        sv = self._shap_explainer.shap_values(instance.reshape(1, -1))
        sv = np.array(sv)
        # Normalise to (1, n_features, n_classes)
        if sv.ndim == 2:
            # (n_features, n_classes) → add batch dim
            sv = sv[np.newaxis, ...]
        return sv

    def _explain_lime(
        self,
        instance: np.ndarray,
        num_features: int,
    ):
        """
        Return a populated LIMERecord for a single instance.
        Importing the dataclass here avoids a circular-import risk if the
        blockchain module is ever split further.
        """
        from Simualated_Blockchain import LIMERecord

        try:
            exp = self._lime_explainer.explain_instance(
                instance,
                self._detector.predict_proba,
                num_features=num_features,
            )
            intercept = float(exp.intercept.get(1, 0.0))
            contributions = [
                {"condition": cond, "weight": float(weight)}
                for cond, weight in exp.as_list(label=1)
            ]
            return LIMERecord(
                available=True,
                intercept=intercept,
                lime_contributions=contributions,
            )
        except Exception as exc:
            print(f"  [lime] Instance explanation failed: {exc}")
            return LIMERecord(available=False)

    def _explain_instance_feature_importance(self, x_test: np.ndarray) -> dict[str, float] | None:
        """
        Return a dictionary of feature importance scores for the given instance,
        using the pre-computed global feature importance from the model.

        This is a simplified example of how one might include model-level
        feature importance in the blockchain record. In a real implementation,
        you might want to compute local feature importance specific to the instance
        (e.g., using SHAP values) rather than using global importance scores.
        """
        return self._detector.explain_with_tabnet_importance(x_test)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pipeline = BlockchainFraudPipeline(
        csv_path="cleaned_datatset_balanced_balanced.csv",
        target_column="FRAUD_TYPE",
        model_name="TabNet-FraudDetector",
        version="1.0.0",
        shap_background_n=100,
    )

    chain = pipeline.run(n_explain=50, num_lime_features=7)

    chain.print_chain()
    chain.save("fraud_blockchain_log.json")

    # Reload and verify integrity
    from Simualated_Blockchain import FraudBlockchain as BC
    reloaded = BC.load("fraud_blockchain_log.json")
    assert reloaded.is_chain_valid(), "Chain integrity check failed after reload!"
    print("\nChain integrity verified ✓")
