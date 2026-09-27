"""Backtest the Phase 6 loop on real history (2019 champion vs 2020 data).

The production model is trained on every labelled week, so there is no
"future" left to test it on. This replays the loop in the past instead:

1. Train a champion on 2019 only (weeks < ``--champion-until``), with the
   production model's hyperparameters, and save it to ``models/backtest/``.
2. Run ``src.pipelines.retrain`` with that champion: drift check on the
   evaluation window (default Mar-May 2020, the COVID shock), a challenger
   trained on everything before that window, head-to-head on the window.

A backtest champion never replaces production — the decision is reported only.
Hyperparameters come from tuning on data up to Jul 2020, a small look-ahead
that affects model settings, not the evaluation data.

Run:
    python -m src.pipelines.backtest
"""
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import joblib
import mlflow
import polars as pl

from src.config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, MODEL_META_PATH, MODELS_DIR
from src.features.pipeline import build_training_pipeline, split_feature_columns
from src.models.metrics import select_threshold
from src.models.train import RANDOM_STATE, cv_oof_proba, make_estimator
from src.models.train_crms import load_features, pipe_kw, to_xy
from src.pipelines import retrain

BACKTEST_DIR = MODELS_DIR / "backtest"


def train_champion(until_week: int, sample: int, folds: int) -> None:
    prod = json.loads(MODEL_META_PATH.read_text())
    model_type, params = prod["model_type"], prod.get("params", {})
    df = load_features().filter(pl.col("WEEK_NUM") < until_week)
    if df.height > sample:
        df = df.sample(n=sample, seed=RANDOM_STATE)
    period = f"{df['date_decision'].min()}..{df['date_decision'].max()}"
    X, y, _ = to_xy(df)
    del df
    num, cat = split_feature_columns(X)
    oof = cv_oof_proba(model_type, X, y, num, cat, folds, params, pipe_kw(model_type))
    threshold, _ = select_threshold(y, oof)
    pipe = build_training_pipeline(num, cat, make_estimator(model_type, params), **pipe_kw(model_type))
    pipe.fit(X, y)

    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, BACKTEST_DIR / "model_pipeline.joblib")
    (BACKTEST_DIR / "model_meta.json").write_text(json.dumps({
        "model_type": model_type, "params": params, "decision_threshold": threshold,
        "train_period": period, "n_train_rows": len(X), "purpose": "backtest champion",
    }, indent=2))
    print(f"backtest champion: {model_type} on {len(X):,} rows ({period}), threshold {threshold:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest drift-triggered retraining on 2019-2020.")
    ap.add_argument("--champion-until", type=int, default=52, help="Champion trains on weeks < this.")
    ap.add_argument("--reference-weeks", type=int, nargs=2, default=[26, 51])
    ap.add_argument("--eval-weeks", type=int, nargs=2, default=[61, 73],
                    help="Default: 2020-03..2020-05, the COVID shock.")
    ap.add_argument("--sample", type=int, default=300_000)
    ap.add_argument("--folds", type=int, default=3)
    args = ap.parse_args()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    train_champion(args.champion_until, args.sample, args.folds)
    record = retrain.run(SimpleNamespace(
        eval_weeks=args.eval_weeks, reference_weeks=args.reference_weeks,
        train_sample=args.sample, drift_sample=20_000, folds=args.folds,
        min_gain=0.002, stability_tol=0.01, force=True, dry_run=True, no_register=True,
        champion_path=str(BACKTEST_DIR / "model_pipeline.joblib"),
    ))
    retrain.REPORTS_DIR.mkdir(exist_ok=True)
    out = retrain.REPORTS_DIR / "backtest_retrain.json"
    out.write_text(json.dumps(record, indent=2, default=str))
    print(f"backtest record: {out}")


if __name__ == "__main__":
    main()
