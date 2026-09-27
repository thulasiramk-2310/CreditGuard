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
    """Replace known Home Credit sentinel values with NaN. Pure & picklable.

    Copies only when there is something to replace — the 2019-2020 feature
    table is ~3 GB, and an unconditional copy doubles peak memory.
    """
    if "DAYS_EMPLOYED" in df.columns:
        df = df.copy()
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(
            DAYS_EMPLOYED_SENTINEL, np.nan
        )
    return df


def none_to_nan(X):
    """Normalize missing text to NaN (categorical columns only).

    Missing text arrives as ``None`` from polars and JSON but as NaN from CSV;
    the imputer only treats NaN as missing. Doing this inside the pipeline makes
    training and serving take the same path. It runs on the categorical columns
    alone: touching the whole ~3 GB frame made pandas copy all of it.
    """
    X = pd.DataFrame(X).astype(object)
    return X.where(X.notna(), np.nan)


def to_float32(X):
    """Cast a transformer's output to float32 (halves memory vs float64)."""
    return np.asarray(X, dtype=np.float32)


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
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    numeric: str = "impute_scale",
) -> SkPipeline:
    """Build the fit-once / reuse-at-inference feature transformer.

    Steps: sentinel cleaning → (numeric branch) + (categorical: "MISSING"
    impute + target encode). No SMOTE here.

    ``numeric`` picks the numeric branch:
    - ``"impute_scale"``: median impute + standard scale (needed by linear models);
    - ``"passthrough"``: cast to float32 and keep NaN. For tree models that handle
      missing values natively; avoids two full float64 copies of large data.
    """
    if numeric == "impute_scale":
        numeric_branch = SkPipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
        cat_steps = []
    elif numeric == "passthrough":
        numeric_branch = FunctionTransformer(to_float32, feature_names_out="one-to-one")
        # Match the numeric dtype so the column stack stays float32.
        cat_steps = [("float32", FunctionTransformer(to_float32, feature_names_out="one-to-one"))]
    else:
        raise ValueError(f"Unknown numeric strategy: {numeric!r}")

    categorical_branch = SkPipeline(
        steps=[
            ("none_to_nan", FunctionTransformer(none_to_nan, feature_names_out="one-to-one")),
            # Missing is its own category, so the encoder learns its risk
            # (missing employer/occupation data is itself a signal).
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            # TargetEncoder needs y at fit time; handles unseen categories at
            # inference by falling back to the prior — so output is never NaN.
            ("encode", TargetEncoder(handle_unknown="value", handle_missing="value")),
            *cat_steps,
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
    smote: bool = True,
    numeric: str = "impute_scale",
    smote_random_state: int = 42,
) -> ImbPipeline:
    """Preprocessor → SMOTE → estimator, for use inside cross-validation.

    Because this is an imbalanced-learn ``Pipeline``, SMOTE runs only on the
    training portion during ``fit`` and is bypassed when scoring validation
    folds — the leakage-safe way to resample. ``smote=False`` drops the step:
    on the ~1.5M-row 2019-2020 data SMOTE's nearest-neighbour search does not
    fit in memory, and gradient boosting ranks well without resampling.

    imbalanced-learn forbids a nested ``Pipeline`` as an intermediate step, so
    we flatten the preprocessor's steps in rather than nesting it. The transform
    logic is byte-for-byte identical to :func:`build_preprocessor` (the object
    serialized for inference) — same steps, same order.
    """
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, numeric=numeric)
    steps = list(preprocessor.steps)
    if smote:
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
