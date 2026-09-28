"""CI training stage: train, compare and register models on every push.

The real 2019-2020 data is license-restricted and 3 GB, so CI cannot train the
production model. This job runs the *same* code path on a synthetic
Home-Credit-shaped dataset with a known signal:

1. validate the data against the application schema
2. train 3 models (logistic regression, random forest, LightGBM) with
   leakage-safe cross-validation (SMOTE inside the folds)
3. log params + metrics of each run to MLflow and compare them
4. register the best one in the MLflow model registry
5. fail the build if the winner misses the AUC floor

A broken feature pipeline, training loop or registry call fails CI before
anything is deployed. The production model itself is trained offline and
shipped through the pinned release in deploy/model.lock.json.

Run:
    python scripts/ci_train.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ID_COLUMN, TARGET  # noqa: E402
from src.data.validate import validate_application  # noqa: E402
from src.features.pipeline import build_training_pipeline, split_feature_columns  # noqa: E402
from src.models.metrics import compute_metrics  # noqa: E402
from src.models.train import cv_oof_proba, make_estimator  # noqa: E402
from src.pipelines.promotion import AUC_FLOOR  # noqa: E402
from tests.conftest import _make_application  # noqa: E402

MODELS = ("logreg", "rf", "lgbm")
PARAMS = {"rf": {"max_depth": 8}, "lgbm": {"n_estimators": 150}}
REGISTERED = "creditguard-ci-model"


def synthetic_data(n: int = 4000):
    """Applicant frame whose default risk falls with the external scores."""
    df = _make_application(n, with_target=True)
    rng = np.random.default_rng(7)
    ext = df[["EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    logit = -1.5 - 5.0 * ext + 0.4 * (df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]).clip(0, 10)
    df[TARGET] = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def main() -> None:
    df = synthetic_data()
    validate_application(df, expect_target=True)
    y = df.pop(TARGET)
    X = df.drop(columns=[ID_COLUMN])
    num, cat = split_feature_columns(X)
    print(f"synthetic data: {len(X):,} rows, default rate {y.mean():.3f}")

    tmp = Path(tempfile.mkdtemp())
    mlflow.set_tracking_uri(f"sqlite:///{(tmp / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("creditguard-ci")

    results = {}
    for name in MODELS:
        with mlflow.start_run(run_name=f"ci-{name}") as run:
            proba = cv_oof_proba(name, X, y, num, cat, folds=3, params=PARAMS.get(name))
            metrics = compute_metrics(y, proba, threshold=0.5)
            mlflow.log_params({"model_type": name, "folds": 3, **PARAMS.get(name, {})})
            mlflow.log_metrics(metrics)
            results[name] = (metrics["auc"], run.info.run_id)
            print(f"  {name:7s} CV AUC {metrics['auc']:.4f}  F1 {metrics['f1']:.4f}")

    runs = mlflow.search_runs(order_by=["metrics.auc DESC"])
    print("MLflow comparison:\n" + runs[["tags.mlflow.runName", "metrics.auc", "metrics.f1"]]
          .to_string(index=False))

    best = max(results, key=lambda k: results[k][0])
    best_auc, run_id = results[best]
    if best_auc < AUC_FLOOR:
        sys.exit(f"best model {best} AUC {best_auc:.4f} is below the floor {AUC_FLOOR}")

    pipe = build_training_pipeline(num, cat, make_estimator(best, PARAMS.get(best)))
    pipe.fit(X, y)
    with mlflow.start_run(run_id=run_id):
        info = mlflow.sklearn.log_model(pipe, name="model", registered_model_name=REGISTERED,
                                        input_example=X.head(2), serialization_format="cloudpickle")
    version = info.registered_model_version
    loaded = mlflow.sklearn.load_model(info.model_uri)
    assert np.allclose(loaded.predict_proba(X.head(50)), pipe.predict_proba(X.head(50)))
    print(f"registered {best} (AUC {best_auc:.4f}) as {REGISTERED} v{version}; reload matches")


if __name__ == "__main__":
    main()
