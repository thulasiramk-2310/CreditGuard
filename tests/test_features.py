"""Feature pipeline guarantees: correct shape, no NaNs post-transform, no leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import TARGET
from src.features.pipeline import (
    DAYS_EMPLOYED_SENTINEL,
    build_preprocessor,
    build_training_pipeline,
    clean_sentinels,
    get_feature_names,
    split_feature_columns,
)


def test_split_excludes_id_and_target(train_df):
    numeric, categorical = split_feature_columns(train_df)
    assert TARGET not in numeric and TARGET not in categorical
    assert "SK_ID_CURR" not in numeric and "SK_ID_CURR" not in categorical
    assert "AMT_CREDIT" in numeric
    assert "CODE_GENDER" in categorical


def test_sentinel_cleaned_to_nan(train_df):
    cleaned = clean_sentinels(train_df)
    assert not (cleaned["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).any()


def test_transform_shape_and_no_nans(train_df):
    numeric, categorical = split_feature_columns(train_df)
    y = train_df[TARGET]
    X = train_df.drop(columns=[TARGET])

    pre = build_preprocessor(numeric, categorical)
    Xt = pre.fit_transform(X, y)

    # One output column per input feature (target encoding keeps it 1:1).
    assert Xt.shape[0] == len(train_df)
    assert Xt.shape[1] == len(numeric) + len(categorical)
    assert not np.isnan(np.asarray(Xt, dtype=float)).any(), "NaNs remain post-transform"


def test_preprocessor_is_stateless_across_calls(train_df, test_df):
    """Transforming test data must not depend on / refit to the test rows."""
    numeric, categorical = split_feature_columns(train_df)
    pre = build_preprocessor(numeric, categorical)
    pre.fit(train_df.drop(columns=[TARGET]), train_df[TARGET])

    once = pre.transform(test_df)
    twice = pre.transform(test_df)
    np.testing.assert_allclose(np.asarray(once, float), np.asarray(twice, float))


def test_smote_only_resamples_during_fit(train_df):
    """SMOTE must balance training data at fit but never inflate predict inputs."""
    numeric, categorical = split_feature_columns(train_df)
    y = train_df[TARGET]
    X = train_df.drop(columns=[TARGET])

    pipe = build_training_pipeline(
        numeric, categorical, LogisticRegression(max_iter=1000)
    )
    pipe.fit(X, y)

    # predict returns exactly one row per input row — no synthetic rows leak out.
    preds = pipe.predict(X)
    assert len(preds) == len(X)


def test_no_target_leakage_into_features(train_df):
    """TARGET must never survive as a feature column after preprocessing."""
    numeric, categorical = split_feature_columns(train_df)
    pre = build_preprocessor(numeric, categorical)
    pre.fit(train_df.drop(columns=[TARGET]), train_df[TARGET])
    out_names = list(pre.named_steps["columns"].get_feature_names_out())
    assert TARGET not in out_names


def test_feature_names_are_real_column_names(train_df):
    """Names must align 1:1 with transform output — categoricals included
    (get_feature_names_out() reports them as positional ints)."""
    numeric, categorical = split_feature_columns(train_df)
    pre = build_preprocessor(numeric, categorical)
    out = pre.fit_transform(train_df.drop(columns=[TARGET]), train_df[TARGET])
    names = get_feature_names(pre)
    assert names == numeric + categorical
    assert len(names) == out.shape[1]


def test_unseen_category_does_not_produce_nan(train_df):
    """Target encoder must fall back to the prior for unseen categories."""
    numeric, categorical = split_feature_columns(train_df)
    pre = build_preprocessor(numeric, categorical)
    pre.fit(train_df.drop(columns=[TARGET]), train_df[TARGET])

    novel = train_df.drop(columns=[TARGET]).head(5).copy()
    novel["ORGANIZATION_TYPE"] = "Type __brand_new__"
    out = pre.transform(novel)
    assert not np.isnan(np.asarray(out, float)).any()


def test_passthrough_keeps_nan_and_float32(train_df):
    """Tree-model preprocessor: numerics untouched (NaN kept), output float32."""
    numeric, categorical = split_feature_columns(train_df)
    pre = build_preprocessor(numeric, categorical, numeric="passthrough")
    X = train_df.drop(columns=[TARGET])
    out = pre.fit_transform(X, train_df[TARGET])
    assert out.dtype == np.float32
    col = get_feature_names(pre).index("EXT_SOURCE_1")
    assert np.isnan(out[:, col]).sum() == X["EXT_SOURCE_1"].isna().sum() > 0


def test_training_pipeline_without_smote_has_no_smote_step(train_df):
    numeric, categorical = split_feature_columns(train_df)
    pipe = build_training_pipeline(numeric, categorical, LogisticRegression(), smote=False)
    assert "smote" not in pipe.named_steps


def test_none_and_nan_categoricals_transform_identically(train_df):
    """Missing text as None (polars, JSON) and as NaN (CSV) must encode the same,
    so a model trained from one source scores the other without skew."""
    numeric, categorical = split_feature_columns(train_df)
    X = train_df.drop(columns=[TARGET])
    X.loc[X.index[:20], "NAME_INCOME_TYPE"] = np.nan
    pre = build_preprocessor(numeric, categorical)
    pre.fit(X, train_df[TARGET])

    as_none = X.head(20).astype({"NAME_INCOME_TYPE": object})
    as_none["NAME_INCOME_TYPE"] = None
    np.testing.assert_array_equal(pre.transform(X.head(20)), pre.transform(as_none))
