"""
Simualated_Blockchain.py
========================
A modular, append-only blockchain pipeline designed to wrap any ML model.
Each block records:
  - Model metadata  (name, version, feature schema)
  - Prediction output
  - Prediction confidence (predict_proba)
  - SHAP explanation values
  - LIME explanation values

The chain is kept in memory but can be persisted to / loaded from JSON.

Public API
----------
    chain = FraudBlockchain(model_name="TabNet-FraudDetector", version="1.0.0")
    block = chain.add_prediction_block(
        instance       = x_row,          # 1-D numpy array
        features       = feature_names,  # list[str]
        detector       = fraud_detector,
        shap_values    = shap_vals,       # optional
        lime_explainer = lime_exp,        # optional
    )
    chain.print_chain()
    chain.save("blockchain.json")
    chain2 = FraudBlockchain.load("blockchain.json")
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Payload dataclasses  (each maps to one "section" of a block)
# ---------------------------------------------------------------------------

@dataclass
class ModelMetadata:
    """Static information about the model that produced this prediction."""
    model_name: str
    version: str
    features: list[str]          # ordered feature names
    n_features: int
    target_classes: list[str] = field(
        default_factory=lambda: ["No Fraud", "Fraud"])


@dataclass
class PredictionRecord:
    """Raw output of model.predict() and model.predict_proba()."""
    predicted_class: int
    predicted_label: str
    # e.g. {"No Fraud": 0.12, "Fraud": 0.88}
    confidence_scores: dict[str, float]
    input_values: dict[str, Any]          # feature_name -> raw value


@dataclass
class SHAPRecord:
    """SHAP explanation for a single instance."""
    available: bool
    base_value: float | None = None
    shap_values: dict[str, float] = field(
        default_factory=dict)   # feature -> SHAP value
    top_features: list[dict] = field(
        default_factory=list)         # sorted by |SHAP|


@dataclass
class LIMERecord:
    """LIME explanation for a single instance."""
    available: bool
    intercept: float | None = None
    lime_contributions: list[dict] = field(
        default_factory=list)   # [{feature, weight, condition}]


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------

@dataclass
class Block:
    """
    A single immutable record in the blockchain.

    Fields
    ------
    index       : position in the chain (0-based)
    timestamp   : Unix epoch when the block was created
    metadata    : ModelMetadata
    prediction  : PredictionRecord
    shap        : SHAPRecord
    lime        : LIMERecord
    model_feature_importance: pre-computed feature importance scores (e.g. from TabNet's built-in method)
    instance_feature_importance: pre-computed feature importance scores for this specific instance (e.g. from TabNet's built-in method)
    previous_hash: SHA-256 of the preceding block (genesis = "0" * 64)
    hash        : SHA-256 of this block's contents
    """
    index: int
    timestamp: float
    metadata: ModelMetadata
    prediction: PredictionRecord
    shap: SHAPRecord
    lime: LIMERecord
    # Optional pre-computed feature importance scores
    previous_hash: str
    hash: str = field(default="", init=False)
    model_feature_importance: np.ndarray | None = None
    instance_feature_importance: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.hash = self._compute_hash()

    # ------------------------------------------------------------------
    # Hashing
    # ------------------------------------------------------------------

    def _compute_hash(self) -> str:
        """Deterministic SHA-256 over the block payload (excluding the hash field itself)."""
        payload = {
            "index": self.index,
            "timestamp": self.timestamp,
            "metadata": asdict(self.metadata),
            "prediction": asdict(self.prediction),
            "shap": asdict(self.shap),
            "lime": asdict(self.lime),
            "model_feature_importance": self.model_feature_importance,
            "instance_feature_importance": self.instance_feature_importance,
            "previous_hash": self.previous_hash,
        }
        raw = json.dumps(payload, sort_keys=True, default=_json_safe)
        return hashlib.sha256(raw.encode()).hexdigest()

    def is_valid(self) -> bool:
        """Verify the block's stored hash matches a fresh computation."""
        return self.hash == self._compute_hash()

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hash"] = self.hash
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Block":
        b = cls(
            index=d["index"],
            timestamp=d["timestamp"],
            metadata=ModelMetadata(**d["metadata"]),
            prediction=PredictionRecord(**d["prediction"]),
            shap=SHAPRecord(**d["shap"]),
            lime=LIMERecord(**d["lime"]),
            model_feature_importance=d["model_feature_importance"],
            instance_feature_importance=d["instance_feature_importance"],
            previous_hash=d["previous_hash"],
        )
        # Restore stored hash (do not recompute — lets integrity check catch tampering)
        b.hash = d["hash"]
        return b

    # ------------------------------------------------------------------
    # Pretty print
    # ------------------------------------------------------------------

    def summary(self) -> str:
        pred = self.prediction
        lines = [
            f"┌─ Block #{self.index}",
            f"│  Model   : {self.metadata.model_name} v{self.metadata.version}",
            f"│  Time    : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.timestamp))}",
            f"│  Predict : class={pred.predicted_class} ({pred.predicted_label})",
            f"│  Confidence: { {k: f'{v:.4f}' for k, v in pred.confidence_scores.items()} }",
        ]
        if self.shap.available and self.shap.top_features:
            top = self.shap.top_features[:3]
            lines.append(
                f"│  SHAP top-3: {[(t['feature'], round(t['shap_value'], 4)) for t in top]}")
        if self.lime.available and self.lime.lime_contributions:
            top_lime = self.lime.lime_contributions[:3]
            lines.append(
                f"│  LIME top-3: {[(t['condition'], round(t['weight'], 4)) for t in top_lime]}")
        if self.model_feature_importance is not None:
            lines.append(
                f"│  ModelFeatImp: {self.model_feature_importance[:3].tolist()} …")
        if self.instance_feature_importance is not None:
            lines.append(
                f"│  InstanceFeatImp: {self.instance_feature_importance[:3].tolist()} …")
        lines.append(f"│  Hash    : {self.hash[:16]}…")
        lines.append(f"└─ PrevHash: {self.previous_hash[:16]}…")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# FraudBlockchain
# ---------------------------------------------------------------------------

class FraudBlockchain:
    """
    Append-only blockchain that records ML prediction events.

    Usage
    -----
    chain = FraudBlockchain("TabNet-FraudDetector", "1.0.0")
    block = chain.add_prediction_block(instance, features, detector,
                                       shap_values=…, lime_explainer=…)
    chain.print_chain()
    chain.save("log.json")
    """

    GENESIS_HASH = "0" * 64

    def __init__(self, model_name: str, version: str):
        self.model_name = model_name
        self.version = version
        self._chain: list[Block] = []

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def add_prediction_block(
        self,
        instance: np.ndarray,
        features: list[str],
        detector,                           # FraudDetector instance
        shap_values: np.ndarray | None = None,
        # shap.KernelExplainer (for base_value)
        shap_explainer=None,
        lime_explainer=None,                # lime.lime_tabular.LimeTabularExplainer
        # Optional pre-computed feature importance scores
        model_feature_importance: np.ndarray | None = None,
        instance_feature_importance: np.ndarray | None = None,
        num_lime_features: int = 7,
        lime_record: LIMERecord | None = None,
    ) -> Block:
        """
        Build and append a block for one prediction instance.

        Parameters
        ----------
        instance        : 1-D numpy array of encoded feature values
        features        : ordered list of feature names
        detector        : trained FraudDetector
        shap_values     : optional pre-computed SHAP values array (shape [n_classes] per feature)
        shap_explainer  : optional KernelExplainer (used to extract base_value)
        lime_explainer  : optional LimeTabularExplainer
        num_lime_features: how many LIME features to record
        lime_record     : optional ready-made LIMERecord (used instead of lime_explainer)
        """
        row = instance.reshape(1, -1)

        # --- metadata ---
        metadata = self._build_metadata(features)

        # --- prediction ---
        prediction = self._build_prediction(row, instance, features, detector)

        # --- SHAP ---
        shap_record = self._build_shap(
            instance, features, shap_values, shap_explainer
        )

        # --- LIME ---
        if lime_record is None:
            lime_record = self._build_lime(
                row, detector, lime_explainer, num_lime_features
            )

        # --- Model Feature Importance ---
        model_feature_importance_record = model_feature_importance if model_feature_importance is not None else None

        # --- Instance Feature Importance ---
        instance_feature_importance_record = instance_feature_importance if instance_feature_importance is not None else None

        # --- block ---
        block = Block(
            index=len(self._chain),
            timestamp=time.time(),
            metadata=metadata,
            prediction=prediction,
            shap=shap_record,
            lime=lime_record,
            model_feature_importance=model_feature_importance_record,
            instance_feature_importance=instance_feature_importance_record,
            previous_hash=self._last_hash(),
        )
        self._chain.append(block)
        return block

    # ------------------------------------------------------------------
    # Chain utilities
    # ------------------------------------------------------------------

    def is_chain_valid(self) -> bool:
        """Verify every block's hash and its link to the previous block."""
        for i, block in enumerate(self._chain):
            if not block.is_valid():
                print(f"  [chain] Block #{i} hash mismatch — chain tampered!")
                return False
            expected_prev = self.GENESIS_HASH if i == 0 else self._chain[i - 1].hash
            if block.previous_hash != expected_prev:
                print(
                    f"  [chain] Block #{i} previous_hash broken — chain tampered!")
                return False
        return True

    def get_block(self, index: int) -> Block:
        return self._chain[index]

    def __len__(self) -> int:
        return len(self._chain)

    def print_chain(self) -> None:
        print(f"\n{'═' * 60}")
        print(
            f"  Blockchain: {self.model_name} v{self.version}  ({len(self)} blocks)")
        print(
            f"  Integrity : {'✓ VALID' if self.is_chain_valid() else '✗ INVALID'}")
        print(f"{'═' * 60}")
        for block in self._chain:
            print(block.summary())
            print()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, filepath: str) -> None:
        """Serialise the full chain to a JSON file."""
        data = {
            "model_name": self.model_name,
            "version": self.version,
            "chain": [b.to_dict() for b in self._chain],
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=_json_safe)
        print(f"  [chain] Saved {len(self._chain)} blocks → {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "FraudBlockchain":
        """Reconstruct a FraudBlockchain from a JSON file."""
        with open(filepath) as f:
            data = json.load(f)
        chain = cls(model_name=data["model_name"], version=data["version"])
        chain._chain = [Block.from_dict(d) for d in data["chain"]]
        valid = chain.is_chain_valid()
        status = "✓ VALID" if valid else "✗ INVALID"
        print(
            f"  [chain] Loaded {len(chain)} blocks from {filepath} — {status}")
        return chain

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _last_hash(self) -> str:
        return self._chain[-1].hash if self._chain else self.GENESIS_HASH

    def _build_metadata(self, features: list[str]) -> ModelMetadata:
        return ModelMetadata(
            model_name=self.model_name,
            version=self.version,
            features=features,
            n_features=len(features),
        )

    def _build_prediction(
        self,
        row: np.ndarray,
        instance: np.ndarray,
        features: list[str],
        detector,
    ) -> PredictionRecord:
        pred_class = int(detector.predict(row)[0])
        proba = detector.predict_proba(row)[0]
        class_names = ["No Fraud", "Fraud"]
        return PredictionRecord(
            predicted_class=pred_class,
            predicted_label=class_names[pred_class],
            confidence_scores={name: float(p)
                               for name, p in zip(class_names, proba)},
            input_values={f: _json_safe(v)
                          for f, v in zip(features, instance)},
        )

    def _build_shap(
        self,
        instance: np.ndarray,
        features: list[str],
        shap_values: np.ndarray | None,
        shap_explainer,
    ) -> SHAPRecord:
        if shap_values is None:
            return SHAPRecord(available=False)

        # shap_values may be shape (n_instances, n_features, n_classes)
        # or (n_instances, n_features) — handle both
        sv = np.array(shap_values)
        if sv.ndim == 3:
            # Take class-1 (Fraud) values for this instance
            vals = sv[0, :, 1]
        elif sv.ndim == 2:
            vals = sv[0]
        else:
            vals = sv

        shap_dict = {f: float(v) for f, v in zip(features, vals)}
        top = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        top_features = [{"feature": f, "shap_value": v} for f, v in top]

        base_value = None
        if shap_explainer is not None:
            try:
                bv = shap_explainer.expected_value
                base_value = float(bv[1]) if hasattr(
                    bv, "__len__") else float(bv)
            except Exception:
                pass

        return SHAPRecord(
            available=True,
            base_value=base_value,
            shap_values=shap_dict,
            top_features=top_features,
        )

    def _build_lime(
        self,
        row: np.ndarray,
        detector,
        lime_explainer,
        num_features: int,
    ) -> LIMERecord:
        if lime_explainer is None:
            return LIMERecord(available=False)

        try:
            exp = lime_explainer.explain_instance(
                row[0],
                detector.predict_proba,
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
            print(f"  [lime] Explanation failed: {exc}")
            return LIMERecord(available=False)

    # def build_model_feature_importance(self, model_feature_importance: np.ndarray | None) -> np.ndarray | None:
    #     """Helper to build the model feature importance record."""
    #     if model_feature_importance is not None:
    #         return np.array(model_feature_importance)
    #     return None

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _json_safe(obj):
    """Convert numpy / non-serialisable types for JSON."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
