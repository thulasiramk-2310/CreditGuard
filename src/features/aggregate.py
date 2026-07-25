"""Config-driven multi-table feature aggregation engine.

Standard loan-default projects use only ``application_train.csv``. Real credit
data is relational: bureau history, prior applications, payment behaviour. This
engine collapses each auxiliary table to one row per applicant (``SK_ID_CURR``)
and joins the results onto the application table — turning ~120 flat features
into a much richer set.

The aggregation spec lives in ``config/features.yaml`` (see that file for the
schema). Adding a table or feature is a YAML edit, not a code change — the same
"feature store as config" pattern production teams use.

Every emitted column is numeric, so it flows through the existing numeric branch
of ``src.features.pipeline`` (median impute + scale). Applicants with no rows in
a table get NaN, which the downstream imputer handles.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from src.config import ID_COLUMN, PROJECT_ROOT, RAW_DIR
from src.data.load import load_application_test, load_application_train

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "features.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _needed_columns(spec: dict) -> list[str]:
    """Columns to read from the source CSV — key + everything referenced."""
    cols = {spec["key"]}
    cols.update(spec.get("numeric", {}).keys())
    cols.update(spec.get("nunique", []) or [])
    cols.update(spec.get("onehot", []) or [])
    return list(cols)


def aggregate_table(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Collapse one auxiliary table to a per-key feature frame (indexed by key)."""
    key = spec["key"]
    prefix = spec["prefix"]
    frames: list[pd.DataFrame] = []

    if spec.get("row_count"):
        frames.append(df.groupby(key).size().rename(f"{prefix}_COUNT").to_frame())

    numeric = spec.get("numeric") or {}
    if numeric:
        g = df.groupby(key).agg(numeric)
        g.columns = [f"{prefix}_{col}_{fn.upper()}" for col, fn in g.columns]
        frames.append(g)

    for col in spec.get("nunique", []) or []:
        s = df.groupby(key)[col].nunique().rename(f"{prefix}_{col}_NUNIQUE")
        frames.append(s.to_frame())

    onehot = spec.get("onehot", []) or []
    if onehot:
        dummies = pd.get_dummies(df[[key] + onehot], columns=onehot, dummy_na=False)
        summed = dummies.groupby(key).sum()
        summed.columns = [f"{prefix}_{c}_SUM" for c in summed.columns]
        frames.append(summed)

    return pd.concat(frames, axis=1)


def build_aggregated_features(
    config: dict | None = None, raw_dir: Path = RAW_DIR
) -> pd.DataFrame:
    """Aggregate every configured table into a single per-applicant frame."""
    config = config or load_config()
    parts: list[pd.DataFrame] = []
    for name, spec in config["tables"].items():
        src = raw_dir / spec["file"]
        df = pd.read_csv(src, usecols=_needed_columns(spec))
        agg = aggregate_table(df, spec)
        print(f"  {name:22s} -> {agg.shape[1]:3d} features for {agg.shape[0]} applicants")
        parts.append(agg)
    return pd.concat(parts, axis=1)


def load_enriched_application(
    which: str = "train",
    *,
    config: dict | None = None,
    raw_dir: Path = RAW_DIR,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Application table left-joined with all aggregated auxiliary features.

    ``which`` is ``"train"`` (includes TARGET) or ``"test"``. ``nrows`` limits
    the *application* rows for quick experiments; aggregation still runs on the
    full auxiliary tables so joined values are correct.
    """
    app = (
        load_application_train(nrows=nrows)
        if which == "train"
        else load_application_test(nrows=nrows)
    )
    agg = build_aggregated_features(config, raw_dir)
    enriched = app.merge(agg, how="left", left_on=ID_COLUMN, right_index=True)
    added = enriched.shape[1] - app.shape[1]
    print(f"  enriched application: {app.shape[1]} -> {enriched.shape[1]} cols (+{added})")
    return enriched


if __name__ == "__main__":
    df = load_enriched_application("train", nrows=5000)
    print(df.shape)
