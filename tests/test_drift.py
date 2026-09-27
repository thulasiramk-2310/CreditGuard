"""Drift detection: PSI math and end-to-end check on a small tree model."""
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from src.features.pipeline import build_training_pipeline, split_feature_columns
from src.monitoring.drift import check_drift, psi, psi_level, top_features


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20_000)
    assert psi(ref, rng.normal(0, 1, 20_000)) < 0.01
    shifted = psi(ref, rng.normal(1.0, 1, 20_000))
    assert shifted > 0.25 and psi_level(shifted) == "major"


def test_psi_handles_empty_bins():
    ref = np.linspace(0, 1, 1000)
    assert np.isfinite(psi(ref, np.full(500, 5.0)))


@pytest.fixture
def tree_pipe(train_df):
    num, cat = split_feature_columns(train_df)
    pipe = build_training_pipeline(num, cat, LGBMClassifier(n_estimators=30, verbose=-1),
                                   smote=False, numeric="passthrough")
    pipe.fit(train_df.drop(columns=["TARGET"]), train_df["TARGET"])
    return pipe


def test_top_features_are_real_columns(tree_pipe, train_df):
    feats = top_features(tree_pipe, 5)
    assert len(feats) == 5 and set(feats) <= set(train_df.columns)


def test_check_drift_flags_shifted_window_only(tree_pipe, train_df):
    X = train_df.drop(columns=["TARGET"])
    ref, same = X.iloc[: len(X) // 2], X.iloc[len(X) // 2:]
    stable = check_drift(tree_pipe, ref, same, n_features=5)
    assert not stable["drift_detected"]

    shifted = same.copy()
    for col in top_features(tree_pipe, 5):
        if pd.api.types.is_numeric_dtype(shifted[col]):
            shifted[col] = shifted[col] * 3 + shifted[col].std() * 2
    drifted = check_drift(tree_pipe, ref, shifted, n_features=5)
    assert drifted["drift_detected"]
    assert drifted["feature_drift"]["n_drifted"] >= 1


def test_feature_missing_in_one_window_counts_as_drift():
    from src.monitoring.drift import feature_drift

    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 500), "new_feat": np.nan})
    cur = pd.DataFrame({"a": rng.normal(0, 1, 500), "new_feat": rng.normal(0, 1, 500)})
    out = feature_drift(ref, cur, ["a", "new_feat"], drift_share=0.3)
    assert out["columns"]["new_feat"]["method"] == "availability"
    assert out["columns"]["new_feat"]["drifted"] and not out["columns"]["a"]["drifted"]
    assert out["n_drifted"] == 1 and out["drift_share"] == 0.5
