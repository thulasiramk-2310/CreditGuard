"""Tests for the config-driven multi-table aggregation engine."""
import pandas as pd

from src.features.aggregate import aggregate_table


def _bureau_like():
    # 3 rows for applicant 1, 1 row for applicant 2.
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 2],
            "AMT_CREDIT_SUM": [100.0, 200.0, 300.0, 50.0],
            "CREDIT_ACTIVE": ["Active", "Closed", "Active", "Closed"],
            "CREDIT_TYPE": ["Car", "Car", "Cash", "Cash"],
        }
    )


SPEC = {
    "key": "SK_ID_CURR",
    "prefix": "BUREAU",
    "row_count": True,
    "numeric": {"AMT_CREDIT_SUM": ["mean", "sum", "max"]},
    "nunique": ["CREDIT_TYPE"],
    "onehot": ["CREDIT_ACTIVE"],
}


def test_row_count_and_numeric_aggs():
    out = aggregate_table(_bureau_like(), SPEC)
    assert out.loc[1, "BUREAU_COUNT"] == 3
    assert out.loc[2, "BUREAU_COUNT"] == 1
    assert out.loc[1, "BUREAU_AMT_CREDIT_SUM_SUM"] == 600.0
    assert out.loc[1, "BUREAU_AMT_CREDIT_SUM_MEAN"] == 200.0
    assert out.loc[1, "BUREAU_AMT_CREDIT_SUM_MAX"] == 300.0


def test_nunique_and_onehot():
    out = aggregate_table(_bureau_like(), SPEC)
    # applicant 1 has two distinct credit types (Car, Cash), applicant 2 one.
    assert out.loc[1, "BUREAU_CREDIT_TYPE_NUNIQUE"] == 2
    assert out.loc[2, "BUREAU_CREDIT_TYPE_NUNIQUE"] == 1
    # one-hot sums: applicant 1 = 2 Active + 1 Closed.
    assert out.loc[1, "BUREAU_CREDIT_ACTIVE_Active_SUM"] == 2
    assert out.loc[1, "BUREAU_CREDIT_ACTIVE_Closed_SUM"] == 1
    assert out.loc[2, "BUREAU_CREDIT_ACTIVE_Active_SUM"] == 0


def test_indexed_by_key_one_row_per_applicant():
    out = aggregate_table(_bureau_like(), SPEC)
    assert out.index.name == "SK_ID_CURR"
    assert list(out.index) == [1, 2]
    assert not out.index.duplicated().any()


def test_all_emitted_features_numeric():
    out = aggregate_table(_bureau_like(), SPEC)
    assert all(pd.api.types.is_numeric_dtype(out[c]) for c in out.columns)
