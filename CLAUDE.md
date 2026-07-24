# CreditGuard-MLOps

## Goal
Production-grade loan default prediction pipeline with full MLOps lifecycle: versioned data, tracked experiments, CI/CD deployment, drift monitoring, automated retraining.

## Stack
- ML: scikit-learn, XGBoost, LightGBM, imbalanced-learn (SMOTE), Optuna
- MLOps: MLflow (tracking + registry), DVC (data versioning)
- Serving: FastAPI, Docker
- CI/CD: GitHub Actions → Railway
- Monitoring: Evidently AI, Prometheus, Grafana

## Dataset
Home Credit Default Risk (Kaggle) — application_train/test, bureau, previous_application. Target: binary default flag, class-imbalanced.

## Phase Plan
- [x] Phase 0 — Setup (repo structure, env, DVC init, MLflow init, dataset pull)
- [x] Phase 1 — Data Layer (EDA, validation, feature pipeline, SMOTE, DVC-tracked processed data)
- [ ] Phase 2 — Model Training (LogReg baseline → RF/XGBoost/LightGBM, Optuna tuning, MLflow registry)
- [ ] Phase 3 — Serving (FastAPI /predict, Docker)
- [ ] Phase 4 — CI/CD (GitHub Actions, Railway auto-deploy, pytest suite)
- [ ] Phase 5 — Monitoring (Evidently drift reports, Prometheus/Grafana)
- [ ] Phase 6 — Automated Retraining (drift-triggered, auto-promote on AUC improvement)

## Repo Structure
- src/data/ — loading, validation
- src/features/ — reusable sklearn/imblearn pipeline (fit once, reused at inference)
- src/models/ — training scripts
- src/api/ — FastAPI app
- notebooks/ — EDA only, no production logic
- tests/ — pytest suite
- data/raw/, data/processed/ — DVC-tracked, gitignored from git
- models/ — MLflow artifacts, gitignored

## Conventions
- Feature pipeline must be joblib-serializable and identical at train + inference time
- SMOTE applied only on training folds, never on test/validation (leakage risk)
- Every training run logged to MLflow with params + metrics (AUC, precision, recall, F1)
- No raw data or model artifacts committed to git — DVC or gitignore only
- Ask before Kaggle API calls or any network operation not yet confirmed

## Current Status
Phase 1 complete — Data Layer built and verified. Ready for Phase 2 (Model Training).

Verified on this machine:
- `.venv` created, `pip install -r requirements.txt` succeeded (~1.29 GB). Resolved: pandas 2.3.3, scikit-learn 1.9.0, imblearn 0.14.2, category_encoders 2.8.1.
- `pytest` → **14 passed** (feature pipeline: no leakage, correct shape, no NaNs, SMOTE-on-fit-only; schema validation fails loudly).
- `git init` (branch `main`) + `dvc init` done; DVC local remote `localremote` → `../dvc-storage` (D:\dvc-storage).
- MLflow tracking URI: `sqlite:///mlflow.db`, artifacts `./mlruns` (db created lazily on first Phase 2 run).

Still gated (needs user go-ahead — network/credentials):
- Kaggle dataset download (`kaggle competitions download -c home-credit-default-risk`). Requires `kaggle.json` + accepted competition rules. Until then `data/raw/` is empty; `python -m src.features.build_features` will raise a clear FileNotFoundError, and tests run on synthetic data (`tests/conftest.py`).
- No git commit made yet — left for user to review/commit.
