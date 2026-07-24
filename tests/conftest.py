"""Shared fixtures: a synthetic Home-Credit-shaped dataset.

Tests must run in CI without the real (gigabyte-scale, credential-gated) Kaggle
data, so we generate a small frame with the same columns, dtypes, class
imbalance, nulls, and the DAYS_EMPLOYED sentinel that the pipeline must handle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ID_COLUMN, TARGET
from src.features.pipeline import DAYS_EMPLOYED_SENTINEL

RNG = np.random.default_rng(42)


def _make_application(n: int, with_target: bool) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            ID_COLUMN: np.arange(100000, 100000 + n),
            "NAME_CONTRACT_TYPE": RNG.choice(["Cash loans", "Revolving loans"], n),
            "CODE_GENDER": RNG.choice(["M", "F"], n),
            "FLAG_OWN_CAR": RNG.choice(["Y", "N"], n),
            "FLAG_OWN_REALTY": RNG.choice(["Y", "N"], n),
            "CNT_CHILDREN": RNG.integers(0, 4, n),
            "AMT_INCOME_TOTAL": RNG.normal(170000, 60000, n).clip(25000),
            "AMT_CREDIT": RNG.normal(600000, 250000, n).clip(45000),
            "AMT_ANNUITY": RNG.normal(27000, 9000, n).clip(2000),
            "AMT_GOODS_PRICE": RNG.normal(540000, 220000, n).clip(40000),
            "NAME_INCOME_TYPE": RNG.choice(
                ["Working", "State servant", "Commercial associate", "Pensioner"], n
            ),
            "NAME_EDUCATION_TYPE": RNG.choice(
                ["Secondary", "Higher education", "Incomplete higher"], n
            ),
            "NAME_FAMILY_STATUS": RNG.choice(
                ["Married", "Single / not married", "Civil marriage"], n
            ),
            "NAME_HOUSING_TYPE": RNG.choice(
                ["House / apartment", "With parents", "Rented apartment"], n
            ),
            "DAYS_BIRTH": RNG.integers(-25000, -7000, n),
            "DAYS_EMPLOYED": RNG.integers(-15000, -100, n),
            "EXT_SOURCE_1": RNG.uniform(0, 1, n),
            "EXT_SOURCE_2": RNG.uniform(0, 1, n),
            "EXT_SOURCE_3": RNG.uniform(0, 1, n),
            # High-cardinality categorical — the reason we target-encode.
            "ORGANIZATION_TYPE": RNG.choice(
                [f"Type {i}" for i in range(40)], n
            ),
        }
    )

    # Inject realistic messiness: nulls in optional cols + the sentinel value.
    null_idx = RNG.choice(n, size=max(1, n // 20), replace=False)
    df.loc[null_idx, "EXT_SOURCE_1"] = np.nan
    df.loc[null_idx, "AMT_ANNUITY"] = np.nan
    df.loc[RNG.choice(n, size=max(1, n // 25), replace=False), "DAYS_EMPLOYED"] = (
        DAYS_EMPLOYED_SENTINEL
    )

    if with_target:
        # ~8% positives, matching the real dataset's imbalance.
        df[TARGET] = (RNG.uniform(0, 1, n) < 0.08).astype(int)
    return df


@pytest.fixture
def train_df() -> pd.DataFrame:
    return _make_application(600, with_target=True)


@pytest.fixture
def test_df() -> pd.DataFrame:
    return _make_application(200, with_target=False)
