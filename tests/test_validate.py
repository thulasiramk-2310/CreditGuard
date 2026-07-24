"""Schema validation must fail loudly on drift and pass on well-formed data."""
from __future__ import annotations

import numpy as np
import pytest

from src.config import TARGET
from src.data.validate import SchemaValidationError, validate_application


def test_valid_train_passes(train_df):
    report = validate_application(train_df, expect_target=True, raise_on_error=False)
    assert report.ok, report.errors


def test_valid_test_passes(test_df):
    report = validate_application(test_df, expect_target=False, raise_on_error=False)
    assert report.ok, report.errors


def test_missing_required_column_raises(train_df):
    broken = train_df.drop(columns=["AMT_CREDIT"])
    with pytest.raises(SchemaValidationError, match="AMT_CREDIT"):
        validate_application(broken, expect_target=True)


def test_missing_target_raises(train_df):
    with pytest.raises(SchemaValidationError, match="TARGET"):
        validate_application(train_df.drop(columns=[TARGET]), expect_target=True)


def test_non_binary_target_raises(train_df):
    bad = train_df.copy()
    bad.loc[bad.index[0], TARGET] = 2
    with pytest.raises(SchemaValidationError, match="binary"):
        validate_application(bad, expect_target=True)


def test_target_present_in_test_flagged_as_leakage(test_df):
    leaky = test_df.copy()
    leaky[TARGET] = 0
    with pytest.raises(SchemaValidationError, match="leakage"):
        validate_application(leaky, expect_target=False)


def test_null_in_non_null_column_raises(train_df):
    bad = train_df.copy()
    bad.loc[bad.index[0], "AMT_INCOME_TOTAL"] = np.nan
    with pytest.raises(SchemaValidationError, match="AMT_INCOME_TOTAL"):
        validate_application(bad, expect_target=True)
