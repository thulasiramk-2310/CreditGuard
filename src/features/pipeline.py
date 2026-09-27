"""Reusable feature engineering pipeline for CreditGuard-MLOps.

Design contract (see CLAUDE.md "Conventions"):
- The **preprocessor** (impute → encode → scale) is a single joblib-serializable
  object, fit once on training data and reused *identically* at inference time.
- **SMOTE is never part of the preprocessor.** It lives only in the training
  pipeline built by :func:`build_training_pipeline`, where imbalanced-learn's
  ``Pipeline`` applies it during ``fit`` (training folds) and automatically
  skips it during ``transform`` / ``predict`` (validation & inference). This is
  what prevents synthetic samples from leaking into evaluation.

Encoding uses target encoding for categoricals (not naive one-hot), which keeps
dimensionality flat for the many high-cardinality columns (e.g. ORGANIZATION_TYPE).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from category_encoders import TargetEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import ID_COLUMN, TARGET

# Home Credit sentinel: DAYS_EMPLOYED == 365243 (~1000 yrs) marks "not employed".
# Left as-is it wrecks scaling, so we map it to NaN and let the imputer handle it.
DAYS_EMPLOYED_SENTINEL = 365243


def clean_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    """Replace known Home Credit sentinel values with NaN. Pure & picklable."""
    df = df.copy()
    if "DAYS_EMPLOYED" in df.columns:
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(
            DAYS_EMPLOYED_SENTINEL, np.nan
        )
    return df


def split_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return ``(numeric_cols, categorical_cols)`` excluding ID and TARGET."""
    drop = {ID_COLUMN, TARGET}
    numeric_cols = [
        c
        for c in df.columns
        if c not in drop and pd.api.types.is_numeric_dtype(df[c])
    ]
    categorical_cols = [
        c
        for c in df.columns
        if c not in drop and not pd.api.types.is_numeric_dtype(df[c])
    ]
    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str]
) -> SkPipeline:
    """Build the fit-once / reuse-at-inference feature transformer.

    Steps: sentinel cleaning → (numeric: median impute + scale) +
    (categorical: most-frequent impute + target encode). No SMOTE here.
    """
    numeric_branch = SkPipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_branch = SkPipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            # TargetEncoder needs y at fit time; handles unseen categories at
            # inference by falling back to the prior — so output is never NaN.
            ("encode", TargetEncoder(handle_unknown="value", handle_missing="value")),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_branch, numeric_cols),
            ("cat", categorical_branch, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return SkPipeline(
        steps=[
            ("clean", FunctionTransformer(clean_sentinels, feature_names_out="one-to-one")),
            ("columns", column_transformer),
        ]
    )


def build_training_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    estimator,
    *,
    smote_random_state: int = 42,
) -> ImbPipeline:
    """Preprocessor → SMOTE → estimator, for use inside cross-validation.

    Because this is an imbalanced-learn ``Pipeline``, SMOTE runs only on the
    training portion during ``fit`` and is bypassed when scoring validation
    folds — the leakage-safe way to resample.

    imbalanced-learn forbids a nested ``Pipeline`` as an intermediate step, so
    we flatten the preprocessor's steps in rather than nesting it. The transform
    logic is byte-for-byte identical to :func:`build_preprocessor` (the object
    serialized for inference) — same steps, same order.
    """
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    steps = list(preprocessor.steps)
    steps.append(("smote", SMOTE(random_state=smote_random_state)))
    steps.append(("model", estimator))
    return ImbPipeline(steps=steps)


def get_feature_names(preprocessor) -> list[str]:
    """Column names produced by a fitted preprocessor, in output order.

    Works on the preprocessor or the full training pipeline (both expose a
    ``columns`` step). ``get_feature_names_out()`` is not used directly: the
    categorical branch's imputer emits a bare ndarray, so the TargetEncoder only
    ever sees positional columns and reports them as ``0..n``. Every branch is
    one-to-one, so each transformer's input column list is also its output list.
    """
    ct = preprocessor.named_steps["columns"]
    names: list[str] = []
    for _, transformer, cols in ct.transformers_:
        if transformer == "drop":
            continue
        names.extend(cols)
    return names
