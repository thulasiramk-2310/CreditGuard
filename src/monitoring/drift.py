"""Drift detection for CreditGuard-MLOps.

Two signals, both comparing a *reference* window (what the model was trained
on) with a *current* window (recent applications):

- **Feature drift** (Evidently ``DataDriftPreset``) on the model's most
  important features — drift in columns the model barely uses is noise.
  Dataset drift is flagged when the share of drifted features reaches
  ``drift_share``.
- **Score drift** — Population Stability Index of the model's predicted
  default probabilities, the credit-industry standard:
  PSI < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift.

Run on the 2019-2020 data (reference = early 2019, current = Jul-Oct 2020):
    python -m src.monitoring.drift --reference-weeks 0 25 --current-weeks 79 91
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PIPELINE_PATH, PROJECT_ROOT
from src.features.pipeline import get_feature_names

REPORTS_DIR = PROJECT_ROOT / "reports"
PSI_MODERATE, PSI_MAJOR = 0.10, 0.25


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index over quantile bins of the reference."""
    reference = np.asarray(reference, float)
    current = np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    eps = 1e-6  # empty bins would make the log term infinite
    ref_share, cur_share = np.clip(ref_share, eps, None), np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_level(value: float) -> str:
    if value > PSI_MAJOR:
        return "major"
    if value > PSI_MODERATE:
        return "moderate"
    return "stable"


def top_features(pipeline, n: int = 30) -> list[str]:
    """Input columns with the highest model importance (tree models)."""
    model = pipeline.named_steps["model"]
    importances = getattr(model, "feature_importances_", None)
    names = get_feature_names(pipeline)
    if importances is None:
        return names[:n]
    order = np.argsort(importances)[::-1][:n]
    return [names[i] for i in order]


def _column_drifted(method: str, value: float, threshold: float) -> bool:
    # p-value tests drift when small; distance metrics drift when large.
    if "p_value" in method.lower() or "test" in method.lower():
        return value < threshold
    return value > threshold


def feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
    *,
    drift_share: float = 0.3,
    html_path: Path | None = None,
) -> dict:
    """Evidently data-drift summary for ``columns``."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    # A feature empty in one window (introduced or retired upstream) cannot be
    # compared statistically — and is itself drift. Flag it, test the rest.
    per_column = {}
    comparable = []
    for col in columns:
        ref_empty, cur_empty = reference[col].isna().all(), current[col].isna().all()
        if ref_empty and cur_empty:
            continue
        if ref_empty or cur_empty:
            per_column[col] = {"method": "availability", "value": 1.0, "threshold": 0.0,
                               "drifted": True,
                               "note": "empty in " + ("reference" if ref_empty else "current")}
        else:
            comparable.append(col)

    if comparable:
        snap = Report([DataDriftPreset(columns=comparable, drift_share=drift_share)]).run(
            current_data=current[comparable], reference_data=reference[comparable]
        )
        if html_path is not None:
            html_path.parent.mkdir(parents=True, exist_ok=True)
            snap.save_html(str(html_path))
        for m in snap.dict()["metrics"]:
            cfg = m["config"]
            if cfg["type"].endswith("ValueDrift"):
                value, threshold = float(m["value"]), float(cfg["threshold"])
                per_column[cfg["column"]] = {
                    "method": cfg["method"], "value": value, "threshold": threshold,
                    "drifted": _column_drifted(cfg["method"], value, threshold),
                }

    n = len(per_column)
    count = sum(c["drifted"] for c in per_column.values())
    share = count / n if n else 0.0
    return {
        "n_columns": n,
        "n_drifted": count,
        "drift_share": share,
        "dataset_drift": share >= drift_share,
        "columns": per_column,
    }


def check_drift(
    pipeline,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    n_features: int = 30,
    drift_share: float = 0.3,
    html_path: Path | None = None,
) -> dict:
    """Feature + score drift between two windows of raw model inputs."""
    cols = top_features(pipeline, n_features)
    feat = feature_drift(reference, current, cols, drift_share=drift_share, html_path=html_path)
    ref_scores = pipeline.predict_proba(reference)[:, 1]
    cur_scores = pipeline.predict_proba(current)[:, 1]
    score_psi = psi(ref_scores, cur_scores)
    return {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "n_reference": len(reference),
        "n_current": len(current),
        "feature_drift": feat,
        "score_psi": score_psi,
        "score_psi_level": psi_level(score_psi),
        "mean_score_reference": float(ref_scores.mean()),
        "mean_score_current": float(cur_scores.mean()),
        # Retraining is warranted when inputs moved broadly or scores shifted a lot.
        "drift_detected": bool(feat["dataset_drift"] or score_psi > PSI_MAJOR),
    }


def _load_weeks(lo: int, hi: int, sample: int, seed: int) -> pd.DataFrame:
    import polars as pl

    from src.features.crms_build import BASE_COLS, load_config

    df = (pl.scan_parquet(PROJECT_ROOT / load_config()["output"])
          .filter(pl.col("WEEK_NUM").is_between(lo, hi)).collect())
    if df.height > sample:
        df = df.sample(n=sample, seed=seed)
    return df.drop(BASE_COLS).with_columns(pl.col(pl.Boolean).cast(pl.Float32)).to_pandas()


def main() -> None:
    ap = argparse.ArgumentParser(description="Feature + score drift report.")
    ap.add_argument("--reference-weeks", type=int, nargs=2, default=[0, 25])
    ap.add_argument("--current-weeks", type=int, nargs=2, default=[79, 91])
    ap.add_argument("--sample", type=int, default=20_000, help="Rows per window.")
    ap.add_argument("--features", type=int, default=30)
    args = ap.parse_args()

    pipeline = joblib.load(MODEL_PIPELINE_PATH)
    ref = _load_weeks(*args.reference_weeks, args.sample, seed=1)
    cur = _load_weeks(*args.current_weeks, args.sample, seed=2)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    html = REPORTS_DIR / f"drift_{stamp}.html"
    result = check_drift(pipeline, ref, cur, n_features=args.features, html_path=html)
    result["reference_weeks"], result["current_weeks"] = args.reference_weeks, args.current_weeks
    (REPORTS_DIR / f"drift_{stamp}.json").write_text(json.dumps(result, indent=2))

    fd = result["feature_drift"]
    print(f"feature drift: {fd['n_drifted']}/{fd['n_columns']} top features "
          f"({fd['drift_share']:.0%}) -> dataset drift {fd['dataset_drift']}")
    print(f"score PSI: {result['score_psi']:.3f} ({result['score_psi_level']}), "
          f"mean score {result['mean_score_reference']:.4f} -> {result['mean_score_current']:.4f}")
    print(f"drift detected: {result['drift_detected']}  report: {html}")


if __name__ == "__main__":
    main()
