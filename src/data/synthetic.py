"""Synthetic 2021-2026 application batches for drift/retraining simulation.

SIMULATION ONLY — never train or evaluate the production model on this.

Each year's batch resamples *real* applications from the most recent real
window (2020 H2), so relationships between features and default are real.
Scenario shifts from ``config/synthetic_rbi.yaml`` are then applied:

- amount features (suffix ``A``) scale with cumulative CPI inflation since 2020;
- days-past-due features (suffix ``P``) scale with the year's ``dpd_stress``;
- the default rate is re-weighted to ``base_rate * default_mult`` by sampling
  defaulters and non-defaulters separately — labels always come from real
  rows, none are invented.

Rows are flagged ``is_synthetic`` and carry ``synthetic_year``.

Run (writes data/synthetic/synthetic_<year>.parquet):
    python -m src.data.synthetic
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import yaml

from src.config import PROJECT_ROOT
from src.features.crms_build import load_config as load_feature_config

CONFIG_PATH = PROJECT_ROOT / "config" / "synthetic_rbi.yaml"
OUT_DIR = PROJECT_ROOT / "data" / "synthetic"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def cumulative_inflation(years: dict, year: int) -> float:
    """Price level of ``year`` relative to 2020 (compounded annual CPI)."""
    level = 1.0
    for y in sorted(years):
        if y <= year:
            level *= 1 + years[y]["inflation"]
    return level


def resample_to_rate(df: pl.DataFrame, n: int, rate: float, rng: np.random.Generator) -> pl.DataFrame:
    """Draw ``n`` rows with replacement so that a ``rate`` share are defaulters."""
    pos = df.filter(pl.col("target") == 1)
    neg = df.filter(pl.col("target") == 0)
    n_pos = int(round(n * rate))
    idx_pos = rng.integers(0, pos.height, n_pos)
    idx_neg = rng.integers(0, neg.height, n - n_pos)
    return pl.concat([pos[idx_pos], neg[idx_neg]]).sample(fraction=1.0, shuffle=True,
                                                         seed=int(rng.integers(1 << 31)))


def apply_shifts(df: pl.DataFrame, price_level: float, dpd_stress: float) -> pl.DataFrame:
    amount_cols = [c for c, t in df.schema.items() if c.endswith(("A", "A_max", "A_mean")) and t.is_numeric()]
    dpd_cols = [c for c, t in df.schema.items() if c.endswith(("P", "P_max", "P_mean")) and t.is_numeric()]
    return df.with_columns(
        [(pl.col(c) * price_level).cast(pl.Float32) for c in amount_cols]
        + [(pl.col(c) * dpd_stress).cast(pl.Float32) for c in dpd_cols]
    )


def generate(cfg: dict | None = None, base: pl.DataFrame | None = None) -> dict[int, pl.DataFrame]:
    cfg = cfg or load_config()
    if base is None:
        path = PROJECT_ROOT / load_feature_config()["output"]
        lo, hi = cfg["base_weeks"]
        base = pl.scan_parquet(path).filter(pl.col("WEEK_NUM").is_between(lo, hi)).collect()
    base_rate = float(base["target"].mean())
    rng = np.random.default_rng(cfg["seed"])
    batches = {}
    for year, s in sorted(cfg["years"].items()):
        rate = min(base_rate * s["default_mult"], 0.5)
        batch = resample_to_rate(base, cfg["rows_per_year"], rate, rng)
        batch = apply_shifts(batch, cumulative_inflation(cfg["years"], year), s["dpd_stress"])
        batches[year] = batch.with_columns(
            pl.lit(True).alias("is_synthetic"), pl.lit(year).alias("synthetic_year")
        )
    return batches


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for year, df in generate().items():
        path = OUT_DIR / f"synthetic_{year}.parquet"
        df.write_parquet(path)
        print(f"{year}: {df.height:,} rows, default rate {df['target'].mean():.4f} -> {path.name}")


if __name__ == "__main__":
    main()
