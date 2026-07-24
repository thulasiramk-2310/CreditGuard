"""Fit the feature pipeline on training data and write processed datasets.

Outputs (all DVC-tracked, never committed to git):
- ``data/processed/train.csv`` — transformed features + ``TARGET``.
- ``data/processed/test.csv``  — transformed features (+ ``SK_ID_CURR``).
- ``models/feature_pipeline.joblib`` — the fitted preprocessor, the single
  source of truth reused at inference time.

Note: SMOTE is intentionally **not** applied here. The processed train set holds
the real, un-resampled rows; resampling happens inside the training pipeline
(``build_training_pipeline``) on training folds only. This keeps the versioned
dataset free of synthetic samples and avoids leakage.

Run:  python -m src.features.build_features
"""
from __future__ import annotations

import joblib
import pandas as pd

from src.config import (
    FEATURE_PIPELINE_PATH,
    ID_COLUMN,
    MODELS_DIR,
    PROCESSED_DIR,
    PROCESSED_TEST,
    PROCESSED_TRAIN,
    TARGET,
)
from src.data.load import load_application_test, load_application_train
from src.data.validate import validate_application
from src.features.pipeline import (
    build_preprocessor,
    get_feature_names,
    split_feature_columns,
)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw application tables...")
    train = load_application_train()
    test = load_application_test()

    print("Validating schemas...")
    validate_application(train, expect_target=True)
    validate_application(test, expect_target=False)

    numeric_cols, categorical_cols = split_feature_columns(train)
    print(f"  {len(numeric_cols)} numeric, {len(categorical_cols)} categorical features")

    y_train = train[TARGET]
    X_train = train.drop(columns=[TARGET])

    print("Fitting preprocessor on training data...")
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    X_train_t = preprocessor.fit_transform(X_train, y_train)
    feature_names = get_feature_names(preprocessor)

    # Transform test with the SAME fitted pipeline — no refit at inference.
    X_test_t = preprocessor.transform(test)

    train_out = pd.DataFrame(X_train_t, columns=feature_names, index=X_train.index)
    train_out[TARGET] = y_train.values

    test_out = pd.DataFrame(X_test_t, columns=feature_names, index=test.index)
    test_out.insert(0, ID_COLUMN, test[ID_COLUMN].values)

    print(f"Writing {PROCESSED_TRAIN} {train_out.shape}")
    train_out.to_csv(PROCESSED_TRAIN, index=False)
    print(f"Writing {PROCESSED_TEST} {test_out.shape}")
    test_out.to_csv(PROCESSED_TEST, index=False)

    print(f"Saving fitted pipeline -> {FEATURE_PIPELINE_PATH}")
    joblib.dump(preprocessor, FEATURE_PIPELINE_PATH)

    print("Done. Next: `dvc add data/processed/train.csv data/processed/test.csv`")


if __name__ == "__main__":
    main()
