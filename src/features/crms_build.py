"""Build the per-application feature table for the Credit Risk Model Stability data.

Home Credit's 2019-2020 data is 15 tables in 32 parquet shards (~245M rows).
This collapses it to one row per ``case_id``, driven by
``config/crms_features.yaml``:

- depth 0 tables (one row per case) are joined as-is;
- depth 1/2 tables are aggregated per case (numeric max/mean, date min/max,
  string distinct counts, row counts);
- dates become days relative to ``date_decision``;
- protected attributes are excluded; near-empty and constant columns dropped.

Polars is used because pandas cannot hold the raw tables in 16 GB of RAM.
Shards of a table hold disjoint case_ids, so each shard is aggregated on its
own and the results stacked. Each table's features are written to a temporary
parquet file, then all are joined onto the base table in streaming mode.

Run:
    python -m src.features.crms_build
"""
from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import yaml

from src.config import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "config" / "crms_features.yaml"
KEY = "case_id"
GROUP_COLS = {"num_group1", "num_group2"}
BASE_COLS = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target"]


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def table_files(source_dir: Path, table: str) -> list[Path]:
    """Shard files of a table, e.g. train_static_0_0/_1 or a single train_person_1."""
    shards = sorted(
        source_dir.glob(f"train_{table}_*.parquet"),
        key=lambda p: int(p.stem.rsplit("_", 1)[1]),
    )
    single = source_dir / f"train_{table}.parquet"
    files = shards or ([single] if single.exists() else [])
    if not files:
        raise FileNotFoundError(f"No parquet files for table '{table}' in {source_dir}")
    return files


def is_date_column(name: str, dtype: pl.DataType) -> bool:
    return name.endswith("D") and (dtype == pl.String or dtype == pl.Date)


def prepare(lf: pl.LazyFrame, dates: pl.LazyFrame, exclude: set[str]) -> pl.LazyFrame:
    """Drop excluded columns; turn dates into days relative to date_decision."""
    schema = lf.collect_schema()
    keep = [c for c in schema if c not in exclude]
    date_cols = [c for c in keep if is_date_column(c, schema[c])]
    lf = lf.select(keep)
    if not date_cols:
        return lf
    as_date = [
        (pl.col(c).str.to_date(strict=False) if schema[c] == pl.String else pl.col(c))
        for c in date_cols
    ]
    return (
        lf.with_columns(as_date)
        .join(dates, on=KEY, how="left")
        .with_columns(
            [
                (pl.col(c) - pl.col("_decision")).dt.total_days().cast(pl.Float32).alias(c)
                for c in date_cols
            ]
        )
        .drop("_decision")
    )


def aggregations(table: str, schema: pl.Schema, cfg: dict) -> list[pl.Expr]:
    """Per-case aggregation expressions for one depth 1/2 table."""
    exprs = [pl.len().cast(pl.Float32).alias(f"{table}_count")]
    for col, dtype in schema.items():
        if col == KEY or col in GROUP_COLS:
            continue
        if col.endswith("D") and dtype.is_numeric():  # converted date, in days
            exprs += [getattr(pl.col(col), a)().cast(pl.Float32).alias(f"{col}_{a}")
                      for a in cfg["date_aggs"]]
        elif dtype.is_numeric() or dtype == pl.Boolean:
            num = pl.col(col).cast(pl.Float32)
            exprs += [getattr(num, a)().cast(pl.Float32).alias(f"{col}_{a}")
                      for a in cfg["numeric_aggs"]]
        else:
            exprs.append(
                pl.col(col).drop_nulls().n_unique().cast(pl.Float32).alias(f"{col}_nunique")
            )
    return exprs


def prune(df: pl.DataFrame, n_cases: int, max_null: float) -> pl.DataFrame:
    """Drop features that are missing for too many cases or have one value."""
    drop = []
    for col in df.columns:
        if col == KEY:
            continue
        s = df.get_column(col)
        coverage = (len(s) - s.null_count()) / n_cases
        if 1 - coverage > max_null or s.drop_nulls().n_unique() <= 1:
            drop.append(col)
    return df.drop(drop)


def build(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    source_dir = PROJECT_ROOT / cfg["source_dir"]
    output = PROJECT_ROOT / cfg["output"]
    exclude = set(cfg.get("exclude_columns", []))
    max_null = cfg["max_null_fraction"]

    base = pl.read_parquet(table_files(source_dir, "base")[0]).select(BASE_COLS)
    base = base.with_columns(pl.col("date_decision").str.to_date())
    n_cases = base.height
    dates = base.lazy().select(KEY, pl.col("date_decision").alias("_decision"))
    print(f"base: {n_cases:,} cases, {base['date_decision'].min()} .. {base['date_decision'].max()}")

    tmp = output.parent / "_crms_parts"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    parts: list[Path] = []
    seen: set[str] = set(BASE_COLS)

    def save(table: str, df: pl.DataFrame) -> None:
        before = df.width - 1
        df = prune(df, n_cases, max_null)
        dupes = seen.intersection(df.columns) - {KEY}
        if dupes:
            raise ValueError(f"{table}: feature names already used: {sorted(dupes)[:5]}")
        seen.update(df.columns)
        path = tmp / f"{table}.parquet"
        df.write_parquet(path)
        parts.append(path)
        print(f"  {table:20s} {df.height:>10,} cases  {df.width - 1:4d} features "
              f"({before - df.width + 1} pruned)")

    for table in cfg["tables"]["depth0"]:
        frames = [prepare(pl.scan_parquet(f), dates, exclude).collect()
                  for f in table_files(source_dir, table)]
        df = pl.concat(frames, how="diagonal_relaxed")
        df = df.with_columns(pl.col(pl.Float64).cast(pl.Float32))
        save(table, df)

    for table in cfg["tables"]["depth1"] + cfg["tables"]["depth2"]:
        frames = []
        for f in table_files(source_dir, table):
            lf = prepare(pl.scan_parquet(f), dates, exclude)
            exprs = aggregations(table, lf.collect_schema(), cfg)
            frames.append(lf.group_by(KEY).agg(exprs).collect(engine="streaming"))
        save(table, pl.concat(frames, how="diagonal_relaxed"))

    joined = base.lazy()
    for path in parts:
        joined = joined.join(pl.scan_parquet(path), on=KEY, how="left")
    output.parent.mkdir(parents=True, exist_ok=True)
    joined.sink_parquet(output)
    shutil.rmtree(tmp, ignore_errors=True)

    width = len(pl.scan_parquet(output).collect_schema())
    print(f"wrote {output} : {n_cases:,} rows x {width - len(BASE_COLS)} features")
    return output


if __name__ == "__main__":
    build()
