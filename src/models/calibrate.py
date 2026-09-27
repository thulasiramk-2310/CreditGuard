"""Tune the decision threshold of the current production model.

``train.py`` now does this as part of every run. This script does the same
step for a model that is already trained, without re-running baselines and
Optuna: it reads the model type + hyperparameters from the latest registered
MLflow model version, rebuilds the same train/holdout split, and picks the
F1-optimal threshold from out-of-fold predictions on the training split.

Writes ``models/model_meta.json`` (read by the API) and logs the threshold to
the registered model's MLflow run.

Run:
    python -m src.models.calibrate
    python -m src.models.calibrate --sample 20000   # fast smoke run
"""
from __future__ import annotations

import argparse
import warnings

import joblib
import mlflow
import yaml
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split

from src.config import (
    MLFLOW_TRACKING_URI,
    MODEL_META_PATH,
    MODEL_PIPELINE_PATH,
    REGISTERED_MODEL_NAME,
    TARGET,
)
from src.data.load import load_application_train
from src.features.aggregate import load_enriched_application
from src.features.pipeline import split_feature_columns
from src.models.train import (
    RANDOM_STATE,
    calibrate_threshold,
    print_calibration,
    write_model_meta,
)


def latest_registered_run(client: MlflowClient):
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    if not versions:
        raise SystemExit(f"No registered versions of '{REGISTERED_MODEL_NAME}'. Train first.")
    latest = max(versions, key=lambda v: int(v.version))
    return latest, client.get_run(latest.run_id)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tune the production model's decision threshold.")
    ap.add_argument("--folds", type=int, default=3, help="Stratified CV folds.")
    ap.add_argument("--sample", type=int, default=None,
                    help="Use a random subsample of N rows (smoke run; does not write meta).")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    version, run = latest_registered_run(client)
    run_params = run.data.params
    model_type = run_params["model_type"]
    # MLflow stores params as strings; YAML parsing restores ints/floats.
    params = {k[3:]: yaml.safe_load(v) for k, v in run_params.items() if k.startswith("hp_")}
    print(f"Model: {REGISTERED_MODEL_NAME} v{version.version} ({model_type}) run {run.info.run_id}")
    print(f"  params: {params}")

    # Load the same feature set the production pipeline was fit on.
    prod_pipe = joblib.load(MODEL_PIPELINE_PATH)
    expected = set(prod_pipe.named_steps["columns"].feature_names_in_)
    enriched = any(c.startswith(("BUREAU_", "PREV_")) for c in expected)
    df = load_enriched_application("train") if enriched else load_application_train()
    missing = expected - set(df.columns)
    if missing:
        raise SystemExit(f"Data lacks {len(missing)} columns the model expects, e.g. {sorted(missing)[:5]}")
    print(f"  data: {'enriched' if enriched else 'raw'} application, {len(df)} rows")

    if args.sample:
        df = df.sample(n=min(args.sample, len(df)), random_state=RANDOM_STATE)
        print(f"  subsampled to {len(df)} rows")

    numeric_cols, categorical_cols = split_feature_columns(df)
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    # Same split as train.py, so the holdout was never seen by tuning.
    X_tr, X_hold, y_tr, y_hold = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    print("\n=== Decision threshold (max OOF F1) + holdout evaluation ===")
    cal = calibrate_threshold(
        model_type, params, X_tr, y_tr, X_hold, y_hold,
        numeric_cols, categorical_cols, args.folds,
    )
    print_calibration(cal)

    if args.sample:
        print("\nSmoke run: not writing model_meta.json or logging to MLflow.")
        return

    write_model_meta(
        MODEL_META_PATH, model_type=model_type, params=params,
        calibration=cal, enriched=enriched,
    )
    print(f"\nsaved serving metadata -> {MODEL_META_PATH}")
    with mlflow.start_run(run_id=run.info.run_id):
        mlflow.log_param("decision_threshold", cal["threshold"])
        mlflow.log_metrics({f"holdout_tuned_{k}": v for k, v in cal["holdout_tuned"].items()})
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME, version.version, "decision_threshold", f"{cal['threshold']:.4f}"
    )
    print(f"logged threshold to run {run.info.run_id} and tagged v{version.version}")


if __name__ == "__main__":
    main()
