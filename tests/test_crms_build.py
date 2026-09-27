"""Feature builder for the 2019-2020 data, run on tiny synthetic parquet shards."""
import polars as pl
import pytest

from src.features import crms_build


@pytest.fixture
def crms_dir(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    pl.DataFrame({
        "case_id": [1, 2, 3],
        "date_decision": ["2020-01-10", "2020-01-20", "2020-02-01"],
        "MONTH": [202001, 202001, 202002],
        "WEEK_NUM": [1, 2, 4],
        "target": [0, 1, 0],
    }).write_parquet(src / "train_base.parquet")
    # depth 0 split over two shards with disjoint case_ids
    pl.DataFrame({"case_id": [1, 2], "amount_1A": [100.0, 200.0],
                  "lastpay_2D": ["2020-01-01", "2020-01-19"], "sex_738L": ["F", "M"],
                  "empty_3A": [None, None], "kind_4M": ["a", "b"]}
                 ).write_parquet(src / "train_static_0_0.parquet")
    pl.DataFrame({"case_id": [3], "amount_1A": [300.0], "lastpay_2D": ["2020-01-31"],
                  "sex_738L": ["F"], "empty_3A": [None], "kind_4M": ["a"]}
                 ).write_parquet(src / "train_static_0_1.parquet")
    # depth 1: case 1 has two rows, case 3 none
    pl.DataFrame({"case_id": [1, 1, 2], "num_group1": [0, 1, 0],
                  "dpd_5P": [0.0, 30.0, 5.0], "opened_6D": ["2019-01-10", "2019-12-10", "2019-06-20"],
                  "status_7M": ["x", "y", "x"]}).write_parquet(src / "train_prev_1.parquet")
    return tmp_path


def cfg(tmp_path):
    return {
        "source_dir": str(tmp_path / "raw"),
        "output": str(tmp_path / "out" / "features.parquet"),
        "tables": {"depth0": ["static_0"], "depth1": ["prev_1"], "depth2": []},
        "numeric_aggs": ["max", "mean"],
        "date_aggs": ["min", "max"],
        "exclude_columns": ["sex_738L"],
        "max_null_fraction": 0.95,
    }


def test_build_one_row_per_case_with_expected_features(crms_dir):
    out = crms_build.build(cfg(crms_dir))
    df = pl.read_parquet(out).sort("case_id")

    assert df.height == 3 and df["case_id"].to_list() == [1, 2, 3]
    assert "sex_738L" not in df.columns          # protected attribute excluded
    assert "empty_3A" not in df.columns          # all-null column pruned
    # date -> days relative to date_decision
    assert df["lastpay_2D"].to_list() == [-9.0, -1.0, -1.0]
    # depth-1 aggregation
    assert df["dpd_5P_max"].to_list() == [30.0, 5.0, None]
    assert df["dpd_5P_mean"].to_list() == [15.0, 5.0, None]
    assert df["prev_1_count"].to_list() == [2.0, 1.0, None]
    assert df["status_7M_nunique"].to_list() == [2.0, 1.0, None]
    assert df["opened_6D_min"].to_list() == [-365.0, -214.0, None]


def test_duplicate_feature_names_across_tables_fail(crms_dir):
    c = cfg(crms_dir)
    c["tables"]["depth0"] = ["static_0", "static_0"]
    with pytest.raises(ValueError, match="already used"):
        crms_build.build(c)
