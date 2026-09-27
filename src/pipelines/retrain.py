"""Phase 6 — drift-triggered retraining with champion/challenger promotion.

One run of the loop a scheduler (cron, GitHub Actions, Airflow) would call:

1. **Drift check** — the champion's reference window vs the newest window
   (feature drift on top features + score PSI, see ``src.monitoring.drift``).
   No drift → stop, unless ``--force``.
2. **Challenger** — retrained on all labelled weeks before the evaluation
   window, with the champion's tuned hyperparameters (no search: cheap and
   comparable). Decision threshold from out-of-fold predictions.
3. **Head-to-head** on the *same unseen, most recent* window: AUC and gini
   stability for champion and challenger.
4. **Promote** only if the challenger's AUC beats the champion's by at least
   ``--min-gain``, its stability is not worse by more than ``--stability-tol``,
   and its AUC clears an absolute floor. On promotion: new MLflow version with
   alias ``champion``, previous model archived, serving files replaced.

Every run writes ``reports/retrain_<time>.json`` with the full decision record.

Run (laptop-friendly defaults cap rows and threads):
    python -m src.pipelines.retrain --eval-weeks 79 91 --reference-weeks 40 65
    python -m src.pipelines.retrain --eval-weeks 79 91 --force --dry-run
"""
from __future__ import annotations

import argparse
import json
import shutil
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import polars as pl

from src.config import (
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_META_FILENAME,
    MODEL_META_PATH,
    MODEL_PIPELINE_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    REGISTERED_MODEL_NAME,
)
from src.features.pipeline import build_training_pipeline, split_feature_columns
from src.models.metrics import compute_metrics, gini_stability, select_threshold
from src.models.train import RANDOM_STATE, cv_oof_proba, make_estimator
from src.models.train_crms import DATASET, load_features, pipe_kw, to_xy
from src.monitoring.drift import check_drift

REPORTS_DIR = PROJECT_ROOT / "reports"
ARCHIVE_DIR = MODELS_DIR / "archive"
AUC_FLOOR = 0.70


def window(df: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    return df.filter(pl.col("WEEK_NUM").is_between(lo, hi))


def evaluate(pipe, X: pd.DataFrame, y: pd.Series, week: pd.Series, threshold: float) -> dict:
    proba = pipe.predict_proba(X)[:, 1]
    m = compute_metrics(y, proba, threshold=threshold)
    m.update(gini_stability(week, y, proba))
    return m


def should_promote(champ: dict, chall: dict, min_gain: float, stability_tol: float) -> tuple[bool, str]:
    gain = chall["auc"] - champ["auc"]
    if chall["auc"] < AUC_FLOOR:
        return False, f"challenger AUC {chall['auc']:.4f} below floor {AUC_FLOOR}"
    if gain < min_gain:
        return False, f"AUC gain {gain:+.4f} below required {min_gain:+.4f}"
    if chall["gini_stability"] < champ["gini_stability"] - stability_tol:
        return False, (f"stability dropped {champ['gini_stability']:.4f} -> "
                       f"{chall['gini_stability']:.4f}")
    return True, f"AUC {champ['auc']:.4f} -> {chall['auc']:.4f} ({gain:+.4f})"


def promote(pipe, meta: dict, input_example: pd.DataFrame, register: bool) -> str | None:
    """Archive the current champion, install the challenger, register it."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for path in (MODEL_PIPELINE_PATH, MODEL_META_PATH):
        if path.exists():
            shutil.copy2(path, ARCHIVE_DIR / f"{path.stem}.{stamp}{path.suffix}")
    joblib.dump(pipe, MODEL_PIPELINE_PATH)
    MODEL_META_PATH.write_text(json.dumps(meta, indent=2))

    if not register:
        return None
    info = mlflow.sklearn.log_model(
        pipe, name="model", input_example=input_example,
        registered_model_name=REGISTERED_MODEL_NAME, serialization_format="cloudpickle",
    )
    version = str(info.registered_model_version)
    mlflow.MlflowClient().set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", version)
    return version


def run(args) -> dict:
    record: dict = {"started_at": datetime.now().isoformat(timespec="seconds"),
                    "eval_weeks": args.eval_weeks, "reference_weeks": args.reference_weeks}
    champion_path = Path(args.champion_path)
    champion = joblib.load(champion_path)
    # Every model keeps its model_meta.json next to it (production included).
    champ_meta = json.loads(champion_path.with_name(MODEL_META_FILENAME).read_text())
    # Only the production champion can be replaced; a backtest champion
    # (e.g. trained on 2019 only) evaluates and reports but never promotes.
    backtest = champion_path.resolve() != MODEL_PIPELINE_PATH.resolve()
    record["champion_path"], record["backtest"] = str(champion_path), backtest
    features = load_features()

    # --- 1. drift ----------------------------------------------------------------
    ref = window(features, *args.reference_weeks)
    cur = window(features, *args.eval_weeks)
    ref_X, _, _ = to_xy(ref.sample(n=min(args.drift_sample, ref.height), seed=1))
    cur_X, _, _ = to_xy(cur.sample(n=min(args.drift_sample, cur.height), seed=2))
    drift = check_drift(champion, ref_X, cur_X,
                        html_path=REPORTS_DIR / f"retrain_drift_{datetime.now():%Y%m%d-%H%M%S}.html")
    record["drift"] = {k: v for k, v in drift.items() if k != "feature_drift"}
    record["drift"]["feature_drift_share"] = drift["feature_drift"]["drift_share"]
    print(f"drift: features {drift['feature_drift']['drift_share']:.0%} drifted, "
          f"score PSI {drift['score_psi']:.3f} ({drift['score_psi_level']}) "
          f"-> detected={drift['drift_detected']}")
    if not drift["drift_detected"] and not args.force:
        record["decision"] = "skipped: no drift"
        return record

    # --- 2. challenger -------------------------------------------------------------
    train_df = features.filter(pl.col("WEEK_NUM") < args.eval_weeks[0])
    if args.train_sample and train_df.height > args.train_sample:
        train_df = train_df.sample(n=args.train_sample, seed=RANDOM_STATE)
    X_tr, y_tr, _ = to_xy(train_df)
    X_ev, y_ev, week_ev = to_xy(cur)
    del features, train_df
    num, cat = split_feature_columns(X_tr)
    model_type, params = champ_meta["model_type"], champ_meta.get("params", {})
    print(f"challenger: {model_type} on {len(X_tr):,} rows (weeks < {args.eval_weeks[0]})")

    oof = cv_oof_proba(model_type, X_tr, y_tr, num, cat, args.folds, params, pipe_kw(model_type))
    threshold, _ = select_threshold(y_tr, oof)
    challenger = build_training_pipeline(num, cat, make_estimator(model_type, params),
                                         **pipe_kw(model_type))
    challenger.fit(X_tr, y_tr)

    # --- 3. head-to-head on the same unseen window ------------------------------
    champ_m = evaluate(champion, X_ev, y_ev, week_ev, champ_meta["decision_threshold"])
    chall_m = evaluate(challenger, X_ev, y_ev, week_ev, threshold)
    record["champion"], record["challenger"] = champ_m, chall_m
    print(f"champion   AUC={champ_m['auc']:.4f} stability={champ_m['gini_stability']:.4f}")
    print(f"challenger AUC={chall_m['auc']:.4f} stability={chall_m['gini_stability']:.4f}")

    # --- 4. promote or keep --------------------------------------------------------
    ok, reason = should_promote(champ_m, chall_m, args.min_gain, args.stability_tol)
    record["decision"] = ("promoted: " if ok else "kept champion: ") + reason
    with mlflow.start_run(run_name="retrain-" + ("promoted" if ok else "rejected")):
        mlflow.log_params({"stage": "retrain", "dataset": DATASET, "model_type": model_type,
                           "eval_weeks": str(args.eval_weeks), "n_train_rows": len(X_tr),
                           "decision_threshold": threshold, "promoted": ok})
        mlflow.log_metrics({f"champion_{k}": v for k, v in champ_m.items()})
        mlflow.log_metrics({f"challenger_{k}": v for k, v in chall_m.items()})
        mlflow.log_metrics({"drift_score_psi": drift["score_psi"],
                            "drift_feature_share": drift["feature_drift"]["drift_share"]})
        if ok and not args.dry_run and not backtest:
            meta = {**champ_meta, "decision_threshold": threshold,
                    "threshold_objective": "max F1 on out-of-fold predictions",
                    "holdout_metrics": {k: chall_m[k] for k in
                                        ("auc", "average_precision", "precision", "recall", "f1")},
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "promoted_by": "src.pipelines.retrain", "eval_weeks": args.eval_weeks}
            record["registered_version"] = promote(challenger, meta, X_ev.head(3),
                                                   register=not args.no_register)
    print(record["decision"])
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description="Drift-triggered retrain + promotion.")
    ap.add_argument("--eval-weeks", type=int, nargs=2, default=[79, 91],
                    help="Newest labelled window: drift target and head-to-head test set.")
    ap.add_argument("--reference-weeks", type=int, nargs=2, default=[40, 65],
                    help="Window representing what the champion was trained on.")
    ap.add_argument("--train-sample", type=int, default=400_000,
                    help="Cap challenger training rows (laptop memory); 0 = all.")
    ap.add_argument("--drift-sample", type=int, default=20_000)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--min-gain", type=float, default=0.002)
    ap.add_argument("--stability-tol", type=float, default=0.01)
    ap.add_argument("--force", action="store_true", help="Retrain even without drift.")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate but never promote.")
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--champion-path", default=str(MODEL_PIPELINE_PATH),
                    help="Champion to challenge. Anything but the production model is a "
                         "backtest: evaluated and reported, never promoted.")
    args = ap.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    record = run(args)
    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / f"retrain_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(record, indent=2, default=str))
    print(f"decision record: {out}")


if __name__ == "__main__":
    main()
