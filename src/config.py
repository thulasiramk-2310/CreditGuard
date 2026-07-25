"""Central path + schema configuration for CreditGuard-MLOps.

Keeping paths in one place means train-time and inference-time code resolve the
same files, and tests can monkeypatch a single module.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_FILES = {
    "application_train": RAW_DIR / "application_train.csv",
    "application_test": RAW_DIR / "application_test.csv",
    "bureau": RAW_DIR / "bureau.csv",
    "previous_application": RAW_DIR / "previous_application.csv",
}

PROCESSED_TRAIN = PROCESSED_DIR / "train.csv"
PROCESSED_TEST = PROCESSED_DIR / "test.csv"

# Serialized feature pipeline — the single source of truth reused at inference.
FEATURE_PIPELINE_PATH = MODELS_DIR / "feature_pipeline.joblib"

# End-to-end fitted pipeline (preprocess + model) saved after training.
MODEL_PIPELINE_PATH = MODELS_DIR / "model_pipeline.joblib"

# --- Schema ----------------------------------------------------------------
TARGET = "TARGET"
ID_COLUMN = "SK_ID_CURR"

# MLflow
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "creditguard-default-risk"
REGISTERED_MODEL_NAME = "creditguard-default-model"
