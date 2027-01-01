"""
TabDDPM_Synthetic_Data_Generator.py
=======================
Wraps the Synthyverse TabDDPMGenerator. Column types are inferred, so it works
on any claims table with a FRAUD_TYPE column. On the NHIS dataset:

    Patient ID | AGE | GENDER | DATE OF ENCOUNTER | DATE OF DISCHARGE |
    Amount Billed | DIAGNOSIS | FRAUD_TYPE

Dataset-specific handling
--------------------------
- Patient ID      → dropped before training; re-attached as sequential ints
- AGE             → numerical
- GENDER          → categorical  (normalised: m/f/FF/MF → M/F/Unknown)
- DATE OF ENCOUNTER / DATE OF DISCHARGE → converted to days-since-min-date
                    (numerical) before training; reconstructed as date strings
                    after sampling
- Amount Billed   → numerical
- DIAGNOSIS       → categorical  (1 771 unique codes – high-cardinality)
- FRAUD_TYPE      → target column (passed to TabDDPMGenerator)

Usage
-----
    python TabDDPM_Synthetic_Data_Generator.py claims.csv --rows 1000 --output synthetic.csv

    from TabDDPM_Synthetic_Data_Generator import SyntheticGenerator
    gen = SyntheticGenerator(epochs=1000, scheduler="cosine", random_state=42)
    gen.fit(df)
    synthetic_df = gen.generate(1000)
    report       = gen.evaluate(df, synthetic_df)
    print(report)

Install
-------
    pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import logging
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from unittest import mock

import torch
from synthyverse.generators import TabDDPMGenerator
from synthyverse.generators.tabddpm_generator import tabddpm
from synthyverse.generators.tabddpm_generator.gaussian_multinomial_diffsuion import (
    GaussianMultinomialDiffusion,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants — column names for the fraud dataset
# ---------------------------------------------------------------------------

# Column that TabDDPM conditions generation on
_TARGET_COL       = "FRAUD_TYPE"

# Dropped before training; re-attached as sequential numbers after generation
_ID_COLS          = ["Patient ID", "NPI"]

_DATE_FMT         = "%Y-%m-%d"

# GENDER normalisation map — raw values found in the dataset
_GENDER_NORM: Dict[str, str] = {
    "f":  "F",
    "F":  "F",
    "m":  "M",
    "M":  "M",
    "FF": "Unknown",
    "MF": "Unknown",
}


# ---------------------------------------------------------------------------
# Stable TabDDPM
# ---------------------------------------------------------------------------
# Synthyverse feeds categories to the network as log-probabilities, so every
# "not this category" is about -69. With dozens of categories that drowns out the
# numeric columns, and sampling runs off to values thousands of times too large,
# which then become the lowest or highest real value. Two changes prevent it:
# the network sees plain probabilities (0 to 1), and each denoising step stays
# inside the range of the training data.

class _CategoriesAsProbabilities:
    """Input hook: turn log-probabilities after the numeric columns into probabilities."""

    def __init__(self, n_numeric: int) -> None:
        self.n_numeric = n_numeric

    def __call__(self, module, args):
        x = args[0]
        return (torch.cat([x[:, : self.n_numeric], x[:, self.n_numeric:].exp()], dim=1), *args[1:])


class _StableDiffusion(GaussianMultinomialDiffusion):
    bounds = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.denoise_fn.register_forward_pre_hook(_CategoriesAsProbabilities(self.num_numerics))

    def _predict_xstart_from_eps(self, *args, **kwargs):
        x_start = super()._predict_xstart_from_eps(*args, **kwargs)
        return x_start if self.bounds is None else x_start.clamp(*self.bounds)


class StableTabDDPMGenerator(TabDDPMGenerator):
    def _fit_diffusion(self, X, cond, discrete_columns, X_val) -> None:
        with mock.patch.object(tabddpm, "GaussianMultinomialDiffusion", _StableDiffusion):
            super()._fit_diffusion(X, cond, discrete_columns, X_val)
        numeric = X[[c for c in self.feature_names_out if c not in discrete_columns]]
        self.diffusion.bounds = tuple(
            torch.tensor(limit.to_numpy(), dtype=torch.float32, device=self.device)
            for limit in (numeric.min(), numeric.max())
        )


# ---------------------------------------------------------------------------
# QualityReport
# ---------------------------------------------------------------------------

@dataclass
class QualityReport:
    """
    Per-column fidelity metrics comparing real vs. synthetic data.

    Attributes
    ----------
    ks_statistics    : KS statistic per numerical column (lower = better).
    ks_p_values      : KS p-value per numerical column (> 0.05 = similar).
    category_coverage: Fraction of real categories seen in synthetic data
                       per categorical column (1.0 = full coverage).
    mean_ks          : Mean KS statistic across all numerical columns.
    mean_coverage    : Mean category coverage across all categorical columns.
    passed           : True when mean_ks < ks_threshold AND
                       mean_coverage >= coverage_threshold.
    """
    ks_statistics:    Dict[str, float] = field(default_factory=dict)
    ks_p_values:      Dict[str, float] = field(default_factory=dict)
    category_coverage: Dict[str, float] = field(default_factory=dict)
    mean_ks:          float = 0.0
    mean_coverage:    float = 1.0
    passed:           bool  = True

    def __str__(self) -> str:
        lines = [
            "── Quality Report ──────────────────────────────────────",
            f"  Status        : {'✓ PASSED' if self.passed else '✗ FAILED'}",
            f"  Mean KS stat  : {self.mean_ks:.4f}   (lower  is better, 0 = identical)",
            f"  Mean coverage : {self.mean_coverage:.4f}   (higher is better, 1 = full)",
        ]
        if self.ks_statistics:
            lines.append("  Numerical KS  :")
            for col, ks in self.ks_statistics.items():
                p = self.ks_p_values.get(col, float("nan"))
                lines.append(f"    {col:<30} ks={ks:.4f}  p={p:.4f}")
        if self.category_coverage:
            lines.append("  Cat coverage  :")
            for col, cov in self.category_coverage.items():
                lines.append(f"    {col:<30} {cov:.4f}")
        lines.append("────────────────────────────────────────────────────────")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# SyntheticGenerator
# ---------------------------------------------------------------------------

class SyntheticGenerator:
    """
    Fit-generate-evaluate wrapper around ``TabDDPMGenerator`` for the
    healthcare fraud dataset.

    Mirrors the Synthyverse API pattern::

        generator = TabDDPMGenerator(target_column="FRAUD_TYPE", ...)
        generator.fit(X, discrete_features)
        X_syn = generator.generate(1000)

    while adding:
      - Automatic preprocessing matched to the dataset schema
      - Inverse postprocessing so output dtypes/values match the original CSV
      - Quality evaluation via KS test + category coverage

    Parameters
    ----------
    The defaults are Synthyverse's own. For the paper's settings use lr=1.5e-4,
    weight_decay=1e-5, n_layers=5 and hidden_units=1024 (Synthyverse gives every
    layer the same width).

    epochs       : Diffusion training epochs. Default 5000.
    scheduler    : Noise schedule — ``"linear"`` or ``"cosine"``. Default
                   ``"cosine"`` (recommended for tabular data).
    random_state : Integer seed for full reproducibility. Default 42.
    batch_size   : Rows per training and sampling batch. Default 4096.
    lr           : Optimiser learning rate. Default 2e-3.
    weight_decay : L2 regularisation. Default 1e-5.
    n_layers     : Hidden layers in the denoising MLP. Default 3.
    hidden_units : Width of each hidden layer. Default 256.
    """

    # QuantileTransformer config (maps numerical columns to N(0,1) before
    # training, reversed after generation so values stay in-distribution)
    _QT_N_QUANTILES  = 1000
    _QT_OUTPUT_DIST  = "normal"

    def __init__(
        self,
        epochs: int = 5000,
        scheduler: str = "cosine",
        random_state: int = 42,
        batch_size: int = 4096,
        lr: float = 2e-3,
        weight_decay: float = 1e-5,
        n_layers: int = 3,
        hidden_units: int = 256,
    ) -> None:
        self.epochs       = epochs
        self.scheduler    = scheduler
        self.random_state = random_state
        self.batch_size   = batch_size
        self.lr           = lr
        self.weight_decay = weight_decay
        self.n_layers     = n_layers
        self.hidden_units = hidden_units
        self._n_generate_calls = 0

        # Preprocessing state — populated during fit()
        self._qt:            Dict[str, QuantileTransformer] = {}  # num cols
        self._le:            Dict[str, LabelEncoder]        = {}  # cat cols
        self._date_ref:      Dict[str, pd.Timestamp]        = {}  # date anchor
        self._decimals:      Dict[str, int]                 = {}  # num cols
        self._exact:         Dict[str, Dict[float, float]]   = {}  # num cols
        self._n_train_rows:  int                            = 0
        self._fitted:        bool                           = False

        # The underlying Synthyverse model
        self._model: Optional[TabDDPMGenerator] = None

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def fit(self, X: pd.DataFrame) -> "SyntheticGenerator":
        """
        Preprocess *X* and train the TabDDPM diffusion model.

        Parameters
        ----------
        X : Raw training DataFrame with a FRAUD_TYPE column. Columns named DATE…
            are dates, numeric columns are numbers, and the rest are categories.

        Returns
        -------
        self — enables method chaining.

        Raises
        ------
        ValueError   : Missing required columns.
        RuntimeError : TabDDPMGenerator training failure.
        """
        self._validate(X)
        self._infer_schema(X)
        self._n_train_rows = len(X)

        logger.info("fit() — %d rows", len(X))

        # Step 1: preprocess into a model-ready DataFrame
        X_proc, discrete_features = self._preprocess(X, fit=True)

        # Step 2: build and train the Synthyverse model
        self._model = StableTabDDPMGenerator(
            target_column=_TARGET_COL,
            epochs=self.epochs,
            lr=self.lr,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            model_params={
                "n_layers_hidden": self.n_layers,
                "n_units_hidden": self.hidden_units,
                "dropout": 0.0,
            },
            scheduler=self.scheduler,
            random_state=self.random_state,
        )
        try:
            self._model.fit(X_proc, discrete_features)
        except Exception as exc:
            raise RuntimeError(
                f"TabDDPMGenerator.fit() failed: {exc}"
            ) from exc

        self._fitted = True
        logger.info("fit() complete.")
        return self

    def generate(self, n_samples: int) -> pd.DataFrame:
        """
        Sample *n_samples* synthetic rows and return a DataFrame whose schema
        matches the original training data (column names, order, and dtypes).

        Parameters
        ----------
        n_samples : Number of rows to generate. Must be >= 1.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        RuntimeError : If called before ``fit()``.
        ValueError   : If ``n_samples < 1``.
        """
        self._require_fitted()
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

        logger.info("generate() — requesting %d rows", n_samples)
        try:
            # Synthyverse reuses one sampling seed by default, which would make
            # every call return the same rows.
            raw: pd.DataFrame = self._model.generate(
                n_samples, random_state=self.random_state + self._n_generate_calls
            )
            self._n_generate_calls += 1
        except Exception as exc:
            raise RuntimeError(
                f"TabDDPMGenerator.generate() failed: {exc}"
            ) from exc

        result = self._postprocess(raw, n_samples)
        logger.info("generate() — returned %d rows", len(result))
        return result

    def evaluate(
        self,
        real: pd.DataFrame,
        synthetic: pd.DataFrame,
        ks_threshold: float = 0.1,
        coverage_threshold: float = 0.9,
    ) -> QualityReport:
        """
        Compare *synthetic* against *real* using KS tests (numerical columns)
        and category coverage (categorical columns).

        Parameters
        ----------
        real               : Original training DataFrame.
        synthetic          : Output of ``generate()``.
        ks_threshold       : Max acceptable mean KS statistic. Default 0.1.
        coverage_threshold : Min acceptable mean category coverage. Default 0.9.

        Returns
        -------
        QualityReport
        """
        self._require_fitted()
        report = QualityReport()

        # Numerical: KS test
        for col in self._num_cols:
            r = real[col].dropna().to_numpy(dtype=float)
            s = synthetic[col].dropna().to_numpy(dtype=float)
            if len(r) == 0 or len(s) == 0:
                continue
            stat, pval = ks_2samp(r, s)
            report.ks_statistics[col] = float(stat)
            report.ks_p_values[col]   = float(pval)

        # Categorical: coverage
        for col in self._cat_cols:
            real_cats = set(real[col].dropna().unique())
            syn_cats  = set(synthetic[col].dropna().unique())
            if not real_cats:
                continue
            report.category_coverage[col] = len(real_cats & syn_cats) / len(real_cats)

        if report.ks_statistics:
            report.mean_ks = float(np.mean(list(report.ks_statistics.values())))
        if report.category_coverage:
            report.mean_coverage = float(
                np.mean(list(report.category_coverage.values()))
            )

        report.passed = (
            report.mean_ks       < ks_threshold
            and report.mean_coverage >= coverage_threshold
        )
        logger.info(
            "evaluate() — mean_ks=%.4f  coverage=%.4f  passed=%s",
            report.mean_ks, report.mean_coverage, report.passed,
        )
        return report

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Pickle the fitted generator (model weights + all preprocessing state)."""
        self._require_fitted()
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Saved → %s", path)

    @classmethod
    def load(cls, path: str) -> "SyntheticGenerator":
        """Load a generator saved with ``save()``."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SyntheticGenerator, got {type(obj)}")
        logger.info("Loaded ← %s", path)
        return obj

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        return (
            f"SyntheticGenerator("
            f"epochs={self.epochs}, scheduler={self.scheduler!r}, "
            f"random_state={self.random_state}, status={status})"
        )

    # -----------------------------------------------------------------------
    # Preprocessing
    # -----------------------------------------------------------------------

    def _preprocess(
        self,
        X: pd.DataFrame,
        *,
        fit: bool,
    ) -> tuple[pd.DataFrame, List[str]]:
        """
        Transform *X* into a model-ready DataFrame and return it alongside
        the list of discrete feature names to pass to ``TabDDPMGenerator.fit()``.

        Transformations
        ---------------
        1. Drop Patient ID (not generative signal).
        2. Normalise GENDER values to {M, F, Unknown}.
        3. Convert date columns to integer days-since-reference.
        4. QuantileTransform all numerical + date-ordinal columns → N(0,1).
        5. LabelEncode all categorical columns → integer class indices.

        When ``fit=True`` all transformers are fitted from *X* and stored
        as instance attributes.  When ``fit=False`` (not used here but kept
        for symmetry) stored transformers are applied without refitting.

        Returns
        -------
        (processed_df, discrete_feature_names)
        """
        df = X.drop(columns=_ID_COLS, errors="ignore").copy()

        # ── GENDER: normalise dirty values ──────────────────────────────────
        if "GENDER" in df.columns:
            df["GENDER"] = (
                df["GENDER"]
                .astype(str)
                .str.strip()
                .map(lambda v: _GENDER_NORM.get(v, "Unknown"))
            )

        # ── Date columns → ordinal (integer days since earliest date) ────────
        for col in self._date_cols:
            parsed = pd.to_datetime(df[col], format=_DATE_FMT, errors="coerce")
            if fit:
                self._date_ref[col] = parsed.min()
            df[col] = (
                (parsed - self._date_ref[col])
                .dt.days
                .fillna(0)
                .astype(int)
            )

        # ── Numerical columns (AGE, Amount Billed) + date ordinals → N(0,1) ─
        num_and_date = self._num_cols + self._date_cols
        for col in num_and_date:
            vals = df[col].astype(float).values.reshape(-1, 1)
            if fit and col in self._num_cols:
                known_vals = df[col].dropna()
                self._decimals[col] = next(
                    (d for d in range(2) if (known_vals.round(d) == known_vals).all()), 2
                )
                self._exact[col] = dict(zip(known_vals.round(self._decimals[col]), known_vals))
            if fit:
                qt = QuantileTransformer(
                    n_quantiles=min(self._QT_N_QUANTILES, len(df)),
                    output_distribution=self._QT_OUTPUT_DIST,
                    random_state=self.random_state,
                )
                qt.fit(vals)
                self._qt[col] = qt
            df[col] = self._qt[col].transform(vals).flatten()

        # ── Categorical columns → LabelEncoder → integer index ───────────────
        discrete_features: List[str] = []
        for col in self._cat_cols:
            series = df[col].fillna("__MISSING__").astype(str)
            if fit:
                le = LabelEncoder()
                le.fit(series)
                self._le[col] = le
            # Map any unseen values to the first known class
            known = set(self._le[col].classes_)
            series = series.apply(
                lambda v: v if v in known else self._le[col].classes_[0]
            )
            df[col]           = self._le[col].transform(series)
            discrete_features.append(col)

        # Reorder columns consistently
        df = df[[c for c in self._num_cols + self._date_cols + self._cat_cols if c in df.columns]]
        return df, discrete_features

    # -----------------------------------------------------------------------
    # Postprocessing
    # -----------------------------------------------------------------------

    def _postprocess(self, raw: pd.DataFrame, n_samples: int) -> pd.DataFrame:
        """
        Reverse all preprocessing transforms on a raw generator output and
        reconstruct the original schema.

        Steps (mirror of _preprocess, reversed)
        ----------------------------------------
        1. Inverse-QuantileTransform numerical + date-ordinal columns.
        2. Clip numerical values to non-negative (AGE, Amount Billed ≥ 0).
        3. Convert date ordinals back to "%Y-%m-%d" strings.
        4. Inverse-LabelEncode categorical columns.
        5. Replace "__MISSING__" sentinels with NaN.
        6. Re-attach Patient ID as a sequential integer range.
        7. Reorder columns to match the original CSV.
        """
        df = raw.copy()

        # ── Inverse QT: numerical + date ordinals ───────────────────────────
        for col in self._num_cols + self._date_cols:
            if col not in df.columns:
                continue
            vals = df[col].values.reshape(-1, 1)
            df[col] = self._qt[col].inverse_transform(vals).flatten()

        # ── Clip to valid ranges, at the precision of the real data ─────────
        # Extra decimals would mark a row as synthetic.
        for col in self._num_cols:
            rounded = df[col].clip(lower=0).round(self._decimals[col])
            # Some real values have more decimals, such as ages filled with the
            # mean. Give a synthetic row the exact real value, not a rounded one.
            df[col] = rounded.map(self._exact[col]).fillna(rounded)

        # ── Reconstruct date strings from ordinal ───────────────────────────
        for col in self._date_cols:
            if col not in df.columns:
                continue
            days = df[col].round().astype(int).clip(lower=0)
            ref  = self._date_ref[col]
            df[col] = (ref + pd.to_timedelta(days, unit="D")).dt.strftime(_DATE_FMT)

        # ── Inverse LabelEncode categorical columns ─────────────────────────
        for col in self._cat_cols:
            if col not in df.columns:
                continue
            le      = self._le[col]
            indices = df[col].round().astype(int).clip(0, len(le.classes_) - 1)
            decoded = le.inverse_transform(indices)
            df[col] = pd.array(decoded, dtype="string")
            df[col] = df[col].replace("__MISSING__", pd.NA)

        # ── FRAUD_TYPE back to int ──────────────────────────────────────────
        if _TARGET_COL in df.columns:
            df[_TARGET_COL] = (
                df[_TARGET_COL]
                .astype(str)
                .str.extract(r"(\d+)", expand=False)
                .fillna(0)
                .astype(int)
            )

        # ── Re-attach Patient ID ────────────────────────────────────────────
        if self._id_col:
            df[self._id_col] = range(1, n_samples + 1)

        # ── Reorder and return ──────────────────────────────────────────────
        df = df.reindex(columns=self._output_cols)
        return df.reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _validate(self, X: pd.DataFrame) -> None:
        """Raise a descriptive ValueError for any schema mismatch."""
        if X.empty:
            raise ValueError("Training DataFrame must not be empty.")
        if _TARGET_COL not in X.columns:
            raise ValueError(f"Training DataFrame is missing the {_TARGET_COL} column.")

    def _infer_schema(self, X: pd.DataFrame) -> None:
        """Sort columns into numbers, dates (named DATE…) and categories."""
        self._output_cols = list(X.columns)
        self._id_col = next((c for c in _ID_COLS if c in X.columns), None)
        features = [c for c in X.columns if c not in (self._id_col, _TARGET_COL)]
        self._date_cols = [c for c in features if c.upper().startswith("DATE")]
        self._num_cols = [
            c for c in features
            if c not in self._date_cols and pd.api.types.is_numeric_dtype(X[c])
        ]
        self._cat_cols = [
            c for c in features if c not in self._date_cols + self._num_cols
        ] + [_TARGET_COL]
        blank = [c for c in self._num_cols if X[c].isna().any()]
        if blank:
            raise ValueError(f"Fill missing numbers before training: {blank}")

    def _require_fitted(self) -> None:
        if not self._fitted or self._model is None:
            raise RuntimeError(
                "SyntheticGenerator has not been fitted. Call fit() first."
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    parser = argparse.ArgumentParser(description="Generate synthetic claims with TabDDPM.")
    parser.add_argument("csv_path")
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--output", default="synthetic_claims.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    generator = SyntheticGenerator(epochs=args.epochs).fit(df)
    X_syn = generator.generate(args.rows)
    X_syn.to_csv(args.output, index=False)
    print(f"Saved {len(X_syn):,} synthetic rows to {args.output}")
    print(generator.evaluate(df, X_syn))
