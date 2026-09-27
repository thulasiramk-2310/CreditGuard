"""Pydantic v2 request/response models for the CreditGuard API.

The scoring input is a single applicant record: the raw application columns as a
flat mapping (same shape as one row of ``application_train`` minus ``TARGET``).
Passing a dict rather than 120 explicit fields keeps the contract flexible — the
feature pipeline is the single source of truth for what columns matter, and
missing values are imputed downstream exactly as at training time.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    applicant: dict[str, Any] = Field(
        ...,
        description="Raw application record: {column_name: value}. "
        "Unknown/missing columns are tolerated and imputed.",
    )


class RiskFactor(BaseModel):
    feature: str
    impact: float = Field(..., description="Signed SHAP contribution to the score.")
    value: Any = Field(None, description="The applicant's value for this feature.")


class Explanation(BaseModel):
    top_risk_factors: list[RiskFactor] = Field(default_factory=list)
    top_protective_factors: list[RiskFactor] = Field(default_factory=list)
    note: str | None = None


class PredictResponse(BaseModel):
    default_probability: float = Field(..., ge=0.0, le=1.0)
    decision: str = Field(
        ..., description="DECLINE if default_probability >= threshold, else APPROVE."
    )
    risk_label: str = Field(..., description="LOW / MEDIUM / HIGH by probability band.")
    threshold: float = Field(..., description="Decision threshold used for the decision.")
    explanation: Explanation


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_source: str | None = None
    n_features_in: int | None = None
    threshold: float
    threshold_source: str = Field(
        ..., description="Path of model_meta.json, or 'default' if not tuned."
    )
