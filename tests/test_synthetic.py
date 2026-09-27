"""Synthetic scenario batches: real labels, controlled rate, documented shifts."""
import numpy as np
import polars as pl
import pytest

from src.data.synthetic import apply_shifts, cumulative_inflation, generate, resample_to_rate


@pytest.fixture
def base():
    rng = np.random.default_rng(0)
    n = 2000
    return pl.DataFrame({
        "case_id": np.arange(n),
        "target": (rng.random(n) < 0.03).astype(np.int64),
        "credamount_1A": rng.uniform(1000, 5000, n).astype(np.float32),
        "pmts_dpd_2P_max": rng.uniform(0, 30, n).astype(np.float32),
        "age_3L": rng.uniform(20, 60, n).astype(np.float32),
    })


def test_cumulative_inflation_compounds():
    years = {2021: {"inflation": 0.10}, 2022: {"inflation": 0.10}}
    assert cumulative_inflation(years, 2021) == pytest.approx(1.10)
    assert cumulative_inflation(years, 2022) == pytest.approx(1.21)


def test_resample_hits_target_rate_with_real_rows(base):
    out = resample_to_rate(base, 1000, 0.10, np.random.default_rng(1))
    assert out.height == 1000 and out["target"].mean() == pytest.approx(0.10)
    assert set(out["case_id"].to_list()) <= set(base["case_id"].to_list())


def test_shifts_scale_amounts_and_dpd_only(base):
    out = apply_shifts(base, price_level=1.2, dpd_stress=1.5)
    np.testing.assert_allclose(out["credamount_1A"], base["credamount_1A"] * 1.2, rtol=1e-6)
    np.testing.assert_allclose(out["pmts_dpd_2P_max"], base["pmts_dpd_2P_max"] * 1.5, rtol=1e-6)
    assert out["age_3L"].equals(base["age_3L"])


def test_generate_flags_rows_and_follows_scenario(base):
    cfg = {"seed": 1, "rows_per_year": 500, "years": {
        2021: {"inflation": 0.05, "default_mult": 2.0, "dpd_stress": 1.0},
        2022: {"inflation": 0.05, "default_mult": 1.0, "dpd_stress": 1.0}}}
    batches = generate(cfg, base=base)
    rate = base["target"].mean()
    assert batches[2021]["target"].mean() == pytest.approx(2 * rate, abs=0.005)
    assert batches[2021]["is_synthetic"].all()
    assert batches[2022]["credamount_1A"].mean() > batches[2021]["credamount_1A"].mean() * 0.95
