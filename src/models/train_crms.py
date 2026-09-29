"""Train the production model on Home Credit's 2019-2020 data.

Input is the per-application feature table built by
``python -m src.features.crms_build`` (1.5M decisions, 2019-01-01..2020-10-05).

Validation is out-of-time: the last ``--holdout-weeks`` weeks are held out and
never seen by model selection, tuning or threshold choice — the model is scored
on the future, as in production. Besides AUC it reports Home Credit's gini
stability score (does ranking power hold week by week?).

Steps:
1. Baselines (LogReg / XGBoost / LightGBM), CV on a sample of the train period.
2. Optuna tuning of the winner on that sample.
3. Decision threshold from out-of-fold predictions on the full train period;
   holdout scored once by a model fit on the train period.
4. Refit on all weeks, register in MLflow, save pipeline + model_meta.json.

SMOTE is off here: on 1.2M rows its nearest-neighbour search does not fit in
memory, and gradient boosting ranks well without resampling. Tree models keep
NaN (LightGBM/XGBoost handle it); only LogReg imputes and scales.

Run:
    python -m src.models.train_crms
    python -m src.models.train_crms --sample 100000 --trials 3 --no-register   # smoke run
"""
from __future__ import annotations

import argparse
import json
import gc
import warnings

import joblib
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from src.config import (
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_META_PATH,
    MODEL_PIPELINE_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    REGISTERED_MODEL_NAME,
)
from src.features.crms_build import BASE_COLS, load_config
from src.features.pipeline import build_training_pipeline, split_feature_columns
from src.models.metrics import gini_stability
from src.models.train import (
    RANDOM_STATE,
    available_models,
    calibrate_threshold,
    cv_oof_metrics,
    make_estimator,
    print_calibration,
    tune,
    write_model_meta,
)

DATASET = "home-credit-crms-2019-2020"
TREE_PIPE = {"smote": False, "numeric": "passthrough"}
LINEAR_PIPE = {"smote": False, "numeric": "impute_scale"}
# Train AUC this far above holdout AUC is flagged as overfitting.
OVERFIT_GAP = 0.05


def pipe_kw(model_type: str) -> dict:
    return LINEAR_PIPE if model_type == "logreg" else TREE_PIPE


def load_features(sample: int | None = None) -> pl.DataFrame:
    path = PROJECT_ROOT / load_config()["output"]
    df = pl.read_parquet(path)
    if df["case_id"].n_unique() != df.height:
        raise ValueError("case_id is not unique in the feature table")
    if set(df["target"].unique().to_list()) - {0, 1}:
        raise ValueError("target must be binary 0/1")
    if sample:
        df = df.sample(n=min(sample, df.height), seed=RANDOM_STATE)
    return df


def load_weeks(lo: int | None = None, hi: int | None = None,
               sample: int | None = None, seed: int = RANDOM_STATE) -> pl.DataFrame:
    """Rows with ``lo <= WEEK_NUM <= hi``, optionally ~``sample`` of them.

    Filtering and sampling happen inside the parquet scan (hash of case_id), so
    only the selected rows are ever materialized — loading the whole 3 GB
    table to keep a slice of it exhausted RAM on the 16 GB laptop.
    """
    lf = pl.scan_parquet(PROJECT_ROOT / load_config()["output"])
    if lo is not None:
        lf = lf.filter(pl.col("WEEK_NUM") >= lo)
    if hi is not None:
        lf = lf.filter(pl.col("WEEK_NUM") <= hi)
    if sample:
        n = lf.select(pl.len()).collect().item()
        if n > sample:
            keep = int(1_000_000 * sample / n)
            lf = lf.filter(pl.col("case_id").hash(seed) % 1_000_000 < keep)
    return lf.collect()


def to_xy(df: pl.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Split a polars frame into (X, y, week) pandas objects, float32 numerics."""
    X = df.drop(BASE_COLS).with_columns(pl.col(pl.Boolean).cast(pl.Float32)).to_pandas()
    return X, df["target"].to_pandas(), df["WEEK_NUM"].to_pandas()


def holdout_auc_by_month(month, y, proba) -> dict[str, float]:
    frame = pd.DataFrame({"m": month.to_numpy(), "y": y.to_numpy(), "p": proba})
    return {str(m): float(roc_auc_score(g["y"], g["p"]))
            for m, g in frame.groupby("m") if g["y"].nunique() == 2}


def week_range(df: pl.DataFrame) -> str:
    return f"{df['date_decision'].min()}..{df['date_decision'].max()}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Train on Home Credit 2019-2020 data.")
    ap.add_argument("--holdout-weeks", type=int, default=13,
                    help="Last N weeks held out for out-of-time evaluation.")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--trials", type=int, default=15, help="Optuna trials for the winner.")
    ap.add_argument("--search-sample", type=int, default=300_000,
                    help="Train-period rows used for baselines + tuning.")
    ap.add_argument("--sample", type=int, default=None,
                    help="Use N random rows of the whole dataset (smoke run).")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--params", type=json.loads, default=None,
                    help="Hyperparameters as JSON; skips baselines and tuning "
                         "(e.g. the best params printed by a previous run).")
    ap.add_argument("--model-type", default="lgbm", help="Model family used with --params.")
    ap.add_argument("--no-register", action="store_true")
    args = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=UserWarning)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    df = load_features(args.sample)
    cut = df["WEEK_NUM"].max() - args.holdout_weeks + 1
    train_df = df.filter(pl.col("WEEK_NUM") < cut)
    hold_df = df.filter(pl.col("WEEK_NUM") >= cut)
    print(f"{df.height:,} rows | train {train_df.height:,} ({week_range(train_df)}) "
          f"| holdout {hold_df.height:,} ({week_range(hold_df)})")
    print(f"default rate: train {train_df['target'].mean():.4f}  holdout {hold_df['target'].mean():.4f}")
    split_info = {
        "dataset": DATASET,
        "train_period": week_range(train_df),
        "holdout_period": week_range(hold_df),
        "holdout_weeks": args.holdout_weeks,
        # The production model is refit on every week (step 4): the automated
        # retraining job treats only weeks after this one as new data.
        "trained_through_week": int(df["WEEK_NUM"].max()),
    }
    del df
    gc.collect()

    X_tr, y_tr, _ = to_xy(train_df)
    X_hold, y_hold, week_hold = to_xy(hold_df)
    month_hold = hold_df["MONTH"].to_pandas()
    del train_df, hold_df
    gc.collect()
    numeric_cols, categorical_cols = split_feature_columns(X_tr)
    print(f"{len(numeric_cols)} numeric + {len(categorical_cols)} categorical features")

    search_idx = X_tr.sample(n=min(args.search_sample, len(X_tr)), random_state=RANDOM_STATE).index
    X_s, y_s = X_tr.loc[search_idx], y_tr.loc[search_idx]

    # --- 1. Baselines ---------------------------------------------------------
    results = {}
    model_types = [] if args.params is not None else [m for m in available_models() if m != "rf"]
    if model_types:
        print(f"\n=== Baseline CV ({args.folds}-fold) on {len(X_s):,} train-period rows ===")
    for model_type in model_types:
        with mlflow.start_run(run_name=f"crms-baseline-{model_type}"):
            m = cv_oof_metrics(model_type, X_s, y_s, numeric_cols, categorical_cols,
                               args.folds, pipe_kw=pipe_kw(model_type))
            mlflow.log_params({"model_type": model_type, "stage": "baseline",
                               "dataset": DATASET, "cv_folds": args.folds,
                               "n_train_rows": len(X_s)})
            mlflow.log_metrics(m)
        results[model_type] = m
        print(f"  {model_type:6s} AUC={m['auc']:.4f}  AP={m['average_precision']:.4f}")
    if args.params is not None:
        best_type, best_params = args.model_type, args.params
        print(f"\nUsing given {best_type} params (baselines + tuning skipped): {best_params}")
    else:
        best_type = max(results, key=lambda k: results[k]["auc"])
        print(f"Best baseline by AUC: {best_type} ({results[best_type]['auc']:.4f})")
        best_params = {}

    # --- 2. Tuning --------------------------------------------------------------
    if args.params is None and not args.no_tune:
        print(f"\n=== Optuna tuning {best_type} ({args.trials} trials, {len(X_s):,} rows) ===")
        best_params, best_auc = tune(best_type, X_s, y_s, numeric_cols, categorical_cols,
                                     args.folds, args.trials, pipe_kw=pipe_kw(best_type))
        print(f"  best CV AUC={best_auc:.4f}  params={best_params}")
    del X_s, y_s
    gc.collect()

    # --- 3. Threshold (OOF, train period) + out-of-time holdout ----------------
    print("\n=== Decision threshold (max OOF F1) + out-of-time holdout ===")
    cal = calibrate_threshold(best_type, best_params, X_tr, y_tr, X_hold, y_hold,
                              numeric_cols, categorical_cols, args.folds,
                              pipe_kw=pipe_kw(best_type))
    print_calibration(cal)
    stability = gini_stability(week_hold, y_hold, cal["hold_proba"])
    print("  holdout " + "  ".join(f"{k}={v:.4f}" for k, v in stability.items()))
    hold_metrics = cal["holdout_tuned"]

    # --- Overfitting check -----------------------------------------------------
    # Same model (fit on the train period) scored on its own training rows,
    # on out-of-fold rows, and on the unseen future weeks. Memorization shows as
    # a train AUC far above the other two.
    train_auc = roc_auc_score(y_tr, cal["pipe"].predict_proba(X_tr)[:, 1])
    overfit = {
        "train_auc": float(train_auc),
        "oof_auc": cal["oof_auc"],
        "holdout_auc": hold_metrics["auc"],
        "train_minus_holdout": float(train_auc - hold_metrics["auc"]),
        "train_minus_oof": float(train_auc - cal["oof_auc"]),
    }
    monthly = holdout_auc_by_month(month_hold, y_hold, cal["hold_proba"])
    print("\n=== Overfitting check ===")
    print(f"  AUC train (in-sample)={overfit['train_auc']:.4f}  OOF={overfit['oof_auc']:.4f}  "
          f"holdout={overfit['holdout_auc']:.4f}  gap train-holdout={overfit['train_minus_holdout']:+.4f}")
    print("  holdout AUC by month: " + "  ".join(f"{m}={a:.4f}" for m, a in monthly.items()))
    if overfit["train_minus_holdout"] > OVERFIT_GAP:
        print(f"  WARNING: train-holdout AUC gap above {OVERFIT_GAP} - model may be overfit")
    input_example = X_hold.head(3)
    del X_tr, y_tr, X_hold, y_hold, cal["pipe"]
    gc.collect()

    # --- 4. Refit on all weeks + registry ---------------------------------------
    print("\n=== Refit on all weeks + MLflow registry ===")
    X_all, y_all, _ = to_xy(load_features(args.sample))
    prod_pipe = build_training_pipeline(numeric_cols, categorical_cols,
                                        make_estimator(best_type, best_params),
                                        **pipe_kw(best_type))
    prod_pipe.fit(X_all, y_all)
    del X_all, y_all
    gc.collect()

    with mlflow.start_run(run_name=f"crms-final-{best_type}") as run:
        mlflow.log_params({"model_type": best_type, "stage": "final", "tuned": args.params is not None or not args.no_tune,
                           "decision_threshold": cal["threshold"], **split_info})
        mlflow.log_params({f"hp_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics({f"holdout_{k}": v for k, v in hold_metrics.items()})
        mlflow.log_metrics({f"holdout_{k}": v for k, v in stability.items()})
        mlflow.log_metrics({f"overfit_{k}": v for k, v in overfit.items()})
        register_name = None if args.no_register else REGISTERED_MODEL_NAME
        mlflow.sklearn.log_model(
            prod_pipe,
            name="model",
            signature=mlflow.models.infer_signature(input_example, cal["hold_proba"][:3]),
            input_example=input_example,
            registered_model_name=register_name,
            serialization_format="cloudpickle",
        )
        print(f"  logged run {run.info.run_id}"
              + (f" and registered as '{register_name}'" if register_name else ""))

    joblib.dump(prod_pipe, MODEL_PIPELINE_PATH)
    write_model_meta(MODEL_META_PATH, model_type=best_type, params=best_params,
                     calibration=cal, enriched=True,
                     extra={**split_info, "holdout_stability": stability,
                            "overfit_check": overfit, "holdout_auc_by_month": monthly})
    print(f"  saved {MODEL_PIPELINE_PATH} and {MODEL_META_PATH}")


if __name__ == "__main__":
    main()
