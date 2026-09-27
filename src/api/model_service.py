"""Model loading, scoring, and SHAP explanation for the CreditGuard API.

The serialized artifact is the end-to-end imbalanced-learn pipeline
(clean -> columns -> smote -> model). At inference SMOTE is bypassed, so
``predict_proba`` runs preprocess + model only. For explanations we peel off the
preprocess steps to get the transformed feature matrix + names, then run a
SHAP ``TreeExplainer`` on the gradient-boosted model.

SHAP is optional: if the library isn't installed the API still scores, and the
explanation carries a note instead of factors.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import DECISION_THRESHOLD, MODEL_META_FILENAME, MODEL_PIPELINE_PATH
from src.features.pipeline import get_feature_names

try:  # optional dependency (Layer 2)
    import shap

    _HAS_SHAP = True
except Exception:  # pragma: no cover
    _HAS_SHAP = False


class ModelService:
    """Wraps the fitted pipeline for scoring + explanation."""

    def __init__(self, model_path=MODEL_PIPELINE_PATH):
        self.model_path = model_path
        self.pipeline = None
        self._explainer = None
        self._feature_names: list[str] = []
        self._expected_columns: list[str] | None = None
        self.threshold: float = DECISION_THRESHOLD
        self.threshold_source = "default"

    def load(self) -> None:
        # Reset first so a failed load leaves no stale model behind.
        self.pipeline = None
        self._explainer = None
        self._expected_columns = None
        self.threshold, self.threshold_source = DECISION_THRESHOLD, "default"
        self._load_meta()  # before the model, so a bad meta file leaves nothing loaded
        self.pipeline = joblib.load(self.model_path)
        # Columns the pipeline was fit on. A single API request may omit the
        # aggregated history features (new applicant with no bureau/prev record);
        # we reindex to these and fill missing with NaN so the imputer handles it.
        cols = getattr(self.pipeline.named_steps["columns"], "feature_names_in_", None)
        self._expected_columns = list(cols) if cols is not None else None
        if _HAS_SHAP:
            try:
                model = self.pipeline.named_steps["model"]
                self._explainer = shap.TreeExplainer(model)
                self._feature_names = get_feature_names(self.pipeline)
            except Exception:
                self._explainer = None

    def _load_meta(self) -> None:
        """Use the tuned threshold from model_meta.json next to the model, if any."""
        meta_path = Path(self.model_path).with_name(MODEL_META_FILENAME)
        if not meta_path.exists():
            return
        meta = json.loads(meta_path.read_text())
        threshold = float(meta["decision_threshold"])
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"decision_threshold out of range in {meta_path}: {threshold}")
        self.threshold, self.threshold_source = threshold, str(meta_path)

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def n_features_in(self) -> int | None:
        if self.pipeline is None:
            return None
        return getattr(self.pipeline, "n_features_in_", None)

    def _to_frame(self, applicant: dict[str, Any]) -> pd.DataFrame:
        df = pd.DataFrame([applicant])
        if self._expected_columns is not None:
            # Add any missing expected columns as NaN, drop unexpected extras,
            # and order exactly as the pipeline was fit.
            df = df.reindex(columns=self._expected_columns)
        # JSON null arrives as None. The imputers only treat NaN as missing, so a
        # None categorical would be target-encoded as an unseen category — a
        # value never seen in training that skews the score badly.
        return df.where(df.notna(), np.nan)

    def missing_share(self, applicant: dict[str, Any]) -> float:
        """Share of the model's input features absent or null in a request."""
        if not self._expected_columns:
            return 0.0
        present = sum(applicant.get(c) is not None for c in self._expected_columns)
        return 1.0 - present / len(self._expected_columns)

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        """Apply only the preprocessing steps (clean + columns)."""
        Xt = self.pipeline.named_steps["clean"].transform(X)
        return self.pipeline.named_steps["columns"].transform(Xt)

    def predict_proba(self, applicant: dict[str, Any]) -> float:
        X = self._to_frame(applicant)
        return float(self.pipeline.predict_proba(X)[0, 1])

    def explain(self, applicant: dict[str, Any], top_k: int = 5) -> dict:
        """Return top signed SHAP contributions, split into risk/protective."""
        if self._explainer is None:
            note = (
                "shap not installed" if not _HAS_SHAP else "explainer unavailable"
            )
            return {"top_risk_factors": [], "top_protective_factors": [], "note": note}

        X = self._to_frame(applicant)
        Xt = self._transform(X)
        with warnings.catch_warnings():
            # shap warns on every LightGBM call that binary output is now a
            # list — handled just below, so keep it out of the request logs.
            warnings.simplefilter("ignore", UserWarning)
            values = self._explainer.shap_values(Xt)
        # Binary tree models may return a list [neg, pos]; take the positive class.
        if isinstance(values, list):
            values = values[1]
        contrib = np.asarray(values)[0]

        raw = Xt[0]  # transformed values, aligned to feature_names
        order = np.argsort(np.abs(contrib))[::-1][:top_k]
        risk, protective = [], []
        for i in order:
            factor = {
                "feature": self._feature_names[i],
                "impact": round(float(contrib[i]), 4),
                "value": round(float(raw[i]), 4),
            }
            (risk if contrib[i] >= 0 else protective).append(factor)
        return {
            "top_risk_factors": risk,
            "top_protective_factors": protective,
            "note": None,
        }
