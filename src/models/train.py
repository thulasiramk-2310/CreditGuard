"""Phase 2 — model training for CreditGuard-MLOps.

Trains a LogisticRegression baseline plus RandomForest / XGBoost / LightGBM,
each wrapped in the leakage-safe training pipeline from
``src.features.pipeline`` (preprocess -> SMOTE-on-fold -> model). Every
candidate is cross-validated and logged to MLflow with AUC / average-precision /
precision / recall / F1. The best candidate by CV AUC is tuned with Optuna,
evaluated on a held-out split, registered to the MLflow Model Registry, and the
fitted end-to-end pipeline is saved to ``models/``.

Why train from RAW here (not ``data/processed/train.csv``): the processed set
had its TargetEncoder fit on the *full* training target, so cross-validating on
it would leak. Building from raw lets TargetEncoder + SMOTE fit **inside** each
fold — the only leakage-safe way to resample and target-encode.

Run:
    python -m src.models.train                    # full data, all models, tune winner
    python -m src.models.train --sample 20000     # fast smoke run on a subsample
    python -m src.models.train --folds 3 --trials 30
    python -m src.models.train --no-tune          # skip Optuna, just compare baselines
"""
from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.config import (
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_META_PATH,
    MODEL_PIPELINE_PATH,
    MODELS_DIR,
    REGISTERED_MODEL_NAME,
    TARGET,
)
from src.data.load import load_application_train
from src.data.validate import validate_application
from src.features.aggregate import load_enriched_application
from src.features.pipeline import build_training_pipeline, split_feature_columns
from src.models.metrics import compute_metrics, select_threshold

RANDOM_STATE = 42

# Optional gradient-boosting libraries. Declared in requirements, but we degrade
# gracefully (skip the model) rather than crash if an import fails.
try:  # pragma: no cover - import guard
    from xgboost import XGBClassifier

    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False

try:  # pragma: no cover - import guard
    from lightgbm import LGBMClassifier

    _HAS_LGBM = True
except Exception:  # pragma: no cover
    _HAS_LGBM = False


def make_estimator(model_type: str, params: dict | None = None):
    """Instantiate a candidate estimator with sensible imbalance-aware defaults."""
    params = params or {}
    if model_type == "logreg":
        return LogisticRegression(
            max_iter=1000, class_weight="balanced", n_jobs=-1, **params
        )
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            **params,
        )
    if model_type == "xgb":
        return XGBClassifier(
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            **params,
        )
    if model_type == "lgbm":
        return LGBMClassifier(
            # subsample_freq=1: LightGBM ignores `subsample` (row bagging) without it.
            n_jobs=-1, random_state=RANDOM_STATE, verbose=-1, subsample_freq=1, **params
        )
    raise ValueError(f"Unknown model_type: {model_type}")


def available_models() -> list[str]:
    models = ["logreg", "rf"]
    if _HAS_XGB:
        models.append("xgb")
    if _HAS_LGBM:
        models.append("lgbm")
    return models


def cv_oof_proba(
    model_type, X, y, numeric_cols, categorical_cols, folds, params=None, pipe_kw=None
):
    """Out-of-fold positive-class probabilities via leakage-safe pipeline CV.

    ``cross_val_predict`` fits the whole pipeline (incl. SMOTE + TargetEncoder)
    on each training fold and predicts the held-out fold — samplers are bypassed
    at predict time, so validation folds are never resampled.
    """
    estimator = make_estimator(model_type, params)
    pipe = build_training_pipeline(numeric_cols, categorical_cols, estimator, **(pipe_kw or {}))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    # n_jobs=1 at the CV level: the estimators already use n_jobs=-1 internally,
    # and nested parallelism is unstable on Windows.
    oof = cross_val_predict(pipe, X, y, cv=skf, method="predict_proba", n_jobs=1)
    return oof[:, 1]


def cv_oof_metrics(
    model_type, X, y, numeric_cols, categorical_cols, folds, params=None, pipe_kw=None
):
    """Out-of-fold AUC/precision/recall/F1 via leakage-safe pipeline CV."""
    oof = cv_oof_proba(model_type, X, y, numeric_cols, categorical_cols, folds, params, pipe_kw)
    return compute_metrics(y, oof)


def calibrate_threshold(
    model_type, params, X_tr, y_tr, X_hold, y_hold, numeric_cols, categorical_cols, folds,
    pipe_kw=None,
) -> dict:
    """Pick the F1-optimal decision threshold and measure it honestly.

    The threshold comes from out-of-fold predictions on the training split only;
    the holdout is scored once, at that threshold, by a pipeline fit on X_tr.
    Returns the threshold, its OOF F1, and holdout metrics at 0.5 and at it.
    """
    oof = cv_oof_proba(
        model_type, X_tr, y_tr, numeric_cols, categorical_cols, folds, params, pipe_kw
    )
    threshold, oof_f1 = select_threshold(y_tr, oof)

    pipe = build_training_pipeline(
        numeric_cols, categorical_cols, make_estimator(model_type, params), **(pipe_kw or {})
    )
    pipe.fit(X_tr, y_tr)
    hold_proba = pipe.predict_proba(X_hold)[:, 1]
    return {
        "threshold": threshold,
        "oof_f1": oof_f1,
        "oof_auc": compute_metrics(y_tr, oof)["auc"],
        "holdout_default": compute_metrics(y_hold, hold_proba),
        "holdout_tuned": compute_metrics(y_hold, hold_proba, threshold=threshold),
        "hold_proba": hold_proba,
        "pipe": pipe,  # fit on X_tr only; reusable for out-of-time evaluation
    }


def write_model_meta(path, *, model_type, params, calibration, enriched, extra=None) -> None:
    """Save serving metadata next to the model pipeline (read by the API)."""
    meta = {
        "model_type": model_type,
        "params": params,
        "enriched": enriched,
        "decision_threshold": calibration["threshold"],
        "threshold_objective": "max F1 on out-of-fold predictions",
        "oof_f1": calibration["oof_f1"],
        "holdout_metrics": calibration["holdout_tuned"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **(extra or {}),
    }
    path.write_text(json.dumps(meta, indent=2))


def print_calibration(cal: dict) -> None:
    print(f"  threshold={cal['threshold']:.4f}  (OOF F1={cal['oof_f1']:.4f})")
    for label, key in (("@0.50", "holdout_default"), ("@tuned", "holdout_tuned")):
        m = cal[key]
        print(f"  holdout {label:7s} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f}  AUC={m['auc']:.4f}")


def suggest_params(trial, model_type):
    """Optuna search space per model family."""
    if model_type == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    if model_type == "rf":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 40),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if model_type == "xgb":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_type == "lgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "num_leaves": trial.suggest_int("num_leaves", 16, 256),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            # Minimum applicants per leaf: large values stop leaves fitting tiny groups.
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 500, log=True),
        }
    raise ValueError(model_type)


def tune(model_type, X, y, numeric_cols, categorical_cols, folds, n_trials, pipe_kw=None):
    """Optuna tuning maximizing CV AUC. Returns (best_params, best_auc)."""

    def objective(trial):
        params = suggest_params(trial, model_type)
        return cv_oof_metrics(
            model_type, X, y, numeric_cols, categorical_cols, folds, params, pipe_kw
        )["auc"]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


def main() -> None:
    ap = argparse.ArgumentParser(description="Train CreditGuard default-risk models.")
    ap.add_argument("--sample", type=int, default=None,
                    help="Train on a random subsample of N rows (fast smoke run).")
    ap.add_argument("--folds", type=int, default=3, help="Stratified CV folds.")
    ap.add_argument("--trials", type=int, default=25, help="Optuna trials for the winner.")
    ap.add_argument("--no-tune", action="store_true", help="Skip Optuna tuning.")
    ap.add_argument("--no-register", action="store_true",
                    help="Skip MLflow Model Registry registration.")
    ap.add_argument("--enriched", action="store_true",
                    help="Use the multi-table aggregated feature set (config/features.yaml).")
    args = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=UserWarning)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    if args.enriched:
        print("Loading enriched application (multi-table aggregation)...")
        df = load_enriched_application("train")
    else:
        print("Loading raw application_train...")
        df = load_application_train()
    validate_application(df, expect_target=True)
    if args.sample:
        df = df.sample(n=min(args.sample, len(df)), random_state=RANDOM_STATE)
        print(f"  subsampled to {len(df)} rows")

    numeric_cols, categorical_cols = split_feature_columns(df)
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    print(f"  {len(X)} rows | {len(numeric_cols)} numeric + {len(categorical_cols)} categorical features")
    print(f"  positive (default) rate: {y.mean():.4f}")

    # Honest holdout for the final tuned model. CV/tuning only see X_tr/y_tr.
    X_tr, X_hold, y_tr, y_hold = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # --- 1. Baseline comparison ------------------------------------------------
    print(f"\n=== Baseline CV ({args.folds}-fold) on {len(X_tr)} rows ===")
    results = {}
    for model_type in available_models():
        with mlflow.start_run(run_name=f"baseline-{model_type}"):
            m = cv_oof_metrics(model_type, X_tr, y_tr, numeric_cols, categorical_cols, args.folds)
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("stage", "baseline")
            mlflow.log_param("cv_folds", args.folds)
            mlflow.log_param("n_train_rows", len(X_tr))
            mlflow.log_metrics(m)
            results[model_type] = m
            print(f"  {model_type:6s} AUC={m['auc']:.4f}  AP={m['average_precision']:.4f}  "
                  f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")

    best_type = max(results, key=lambda k: results[k]["auc"])
    print(f"\nBest baseline by AUC: {best_type} ({results[best_type]['auc']:.4f})")

    # --- 2. Optuna tuning of the winner ---------------------------------------
    best_params: dict = {}
    if not args.no_tune:
        print(f"\n=== Optuna tuning {best_type} ({args.trials} trials) ===")
        best_params, best_auc = tune(
            best_type, X_tr, y_tr, numeric_cols, categorical_cols, args.folds, args.trials
        )
        print(f"  best CV AUC={best_auc:.4f}  params={best_params}")

    # --- 3. Decision threshold (OOF) + holdout evaluation --------------------
    print("\n=== Decision threshold (max OOF F1) + holdout evaluation ===")
    cal = calibrate_threshold(
        best_type, best_params, X_tr, y_tr, X_hold, y_hold,
        numeric_cols, categorical_cols, args.folds,
    )
    print_calibration(cal)
    hold_metrics = cal["holdout_tuned"]
    hold_proba = cal["hold_proba"]

    # --- 4. Refit on ALL data, log + register the production model ------------
    print("\n=== Refit on full data + MLflow registry ===")
    prod_estimator = make_estimator(best_type, best_params)
    prod_pipe = build_training_pipeline(numeric_cols, categorical_cols, prod_estimator)
    prod_pipe.fit(X, y)

    with mlflow.start_run(run_name=f"final-{best_type}") as run:
        mlflow.log_param("model_type", best_type)
        mlflow.log_param("stage", "final")
        mlflow.log_param("tuned", not args.no_tune)
        for k, v in best_params.items():
            mlflow.log_param(f"hp_{k}", v)
        mlflow.log_param("decision_threshold", cal["threshold"])
        mlflow.log_metrics({f"holdout_{k}": v for k, v in hold_metrics.items()})

        signature = mlflow.models.infer_signature(X_hold, hold_proba)
        register_name = None if args.no_register else REGISTERED_MODEL_NAME
        mlflow.sklearn.log_model(
            prod_pipe,
            name="model",
            signature=signature,
            input_example=X_hold.head(3),
            registered_model_name=register_name,
            # cloudpickle: the pipeline contains a custom FunctionTransformer
            # (clean_sentinels), which skops (the default) cannot serialize.
            serialization_format="cloudpickle",
        )
        print(f"  logged run {run.info.run_id}"
              + (f" and registered as '{register_name}'" if register_name else ""))

    joblib.dump(prod_pipe, MODEL_PIPELINE_PATH)
    print(f"  saved fitted pipeline -> {MODEL_PIPELINE_PATH}")
    write_model_meta(
        MODEL_META_PATH, model_type=best_type, params=best_params,
        calibration=cal, enriched=args.enriched,
    )
    print(f"  saved serving metadata -> {MODEL_META_PATH}")
    print("\nDone. Inspect runs:  mlflow ui --backend-store-uri "
          f"{MLFLOW_TRACKING_URI} --port 5000")


if __name__ == "__main__":
    main()
