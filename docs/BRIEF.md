# Assignment brief → CreditGuard

How each requirement of *Project 2: Loan Default Prediction* is met, where to
find it, and answers to the listed interview questions.

## Requirements

| Brief | Where it is |
|---|---|
| **Business problem**: production-grade default prediction, operationalised with MLOps | Live service https://creditguard-production-0556.up.railway.app, retraining loop in `src/pipelines/` |
| **Dataset**: Kaggle / synthetic enterprise data | Home Credit – Credit Risk Model Stability 2019–2020 (Kaggle, 1.53M loans) for training; RBI-anchored synthetic 2021–2026 years for simulation only (`src/data/synthetic.py`) |
| **Success metrics**: Accuracy / F1 / AUC | AUC 0.868, F1 0.252, precision 0.206, recall 0.326, accuracy 95.9% on unseen months (`docs/RESULTS.md`). AUC is primary: with a 2% default rate, accuracy is 98% for a model that approves everyone |
| **Business KPIs** | 38% of expected credit loss avoided, 96.7% approval rate, approved-book default rate 2.1% → 1.5%, net benefit ≈97k per 1,000 applications (`src/models/business.py`, UI Model tab) |
| **Architecture** | Data → validation (`src/data/validate.py`) → features (`src/features/`) → training (`src/models/train_crms.py`) → MLflow tracking + registry (`creditguard-default-model`, alias `champion`) → FastAPI (`src/api/`) → Docker (`Dockerfile`) → CI/CD (`.github/workflows/ci.yml`) → cloud (Railway) → monitoring (`monitoring/`, `src/monitoring/`) |
| **Folder structure** | `/data` DVC-tracked · `/notebooks` EDA · `/src` code · `/tests` 65 tests · `/models` artifacts (gitignored) · `/pipelines` → `src/pipelines/` · `/deployment` → `Dockerfile`, `railway.json`, `deploy/`, `.github/workflows/` · `/monitoring` Prometheus + Grafana config |
| **Steps 1–9** | ingestion `src/data/load.py`, `src/features/crms_build.py` · validation `src/data/validate.py` · EDA `notebooks/01_eda.ipynb` · features 481 (polars aggregates of 30+ tables) · training LogReg/XGBoost/LightGBM + Optuna · tracking MLflow · packaging Docker + pinned model release · deployment Railway · monitoring Evidently/PSI + Prometheus/Grafana |
| **Tech stack** | Python, pandas/polars, scikit-learn, LightGBM, XGBoost, MLflow, DVC, FastAPI, Docker, GitHub Actions, Prometheus, Grafana, Evidently. Cloud: Railway instead of AWS/Azure (see below) |
| **CI/CD**: push → tests → train → register → build → deploy | `test` (pytest) → `train` (3 models on synthetic data, compared in MLflow, best registered, reload verified) → `docker` (build + container health) → `deploy` (verified model release + `railway up`) |
| **Monitoring**: latency, throughput, drift, accuracy, failures, resources | Latency histogram, request rate, 5xx rate, CPU and memory (Grafana + UI live panel) · feature drift (Evidently) + score drift (PSI) + missing-feature share · accuracy/AUC per month on labelled data + retraining backtest · 5 Prometheus alert rules |

### Hands-on exercises

| Exercise | Done |
|---|---|
| Train 3 models | Logistic regression, XGBoost, LightGBM on real data (plus RF in CI) |
| Compare metrics in MLflow | `mlflow ui --backend-store-uri sqlite:///mlflow.db` → experiment `creditguard-default-risk`; CI prints the comparison table |
| FastAPI endpoint | `POST /predict`, `POST /predict/simple`, `/health`, `/metrics`, `/docs` |
| Dockerize | `Dockerfile` (non-root, healthcheck, model mounted or staged) |
| GitHub Actions workflow | `.github/workflows/ci.yml` |
| Deploy to cloud | Railway, auto-deploy on push to `main` |
| Monitoring dashboard | Grafana (`docker compose up`), plus the Data & drift tab in the UI |

### Cloud: why Railway, not AWS/Azure

The brief lists AWS/Azure. Railway runs the same Docker image with a
healthcheck-gated rollout and needs no billing setup for a student project.
Nothing is Railway-specific except `railway.json` and one CI step: the image
runs unchanged on AWS App Runner / ECS or Azure Container Apps, and the DVC
remote can be switched to S3 (`dvc remote add -d s3remote s3://…`).

## Interview questions

**How do you detect drift?**
Three signals, run by `src/monitoring/drift.py` and the live metrics:
1. *Feature (data) drift* — Evidently compares the model's 30 most important
   features between a reference window and the current window (statistical
   test per feature). Dataset drift = at least 30% of them drifted.
2. *Score (prediction) drift* — PSI of the predicted probabilities:
   < 0.10 stable, 0.10–0.25 moderate, > 0.25 major.
3. *Live* — Prometheus tracks the score distribution, decline rate and share
   of missing features per request; alerts fire on a decline-rate shift or a
   missing-feature spike.

Drift (dataset drift or PSI > 0.25) triggers retraining. **Automation:** a
weekly Windows Task Scheduler job (`src.pipelines.auto_retrain`) checks for
new labelled weeks, runs the drift check, retrains and applies the promotion
gates, and on promotion publishes the model and pushes the lock file — CI then
deploys it to Railway. No human step between new data and a deployed model. *Concept* drift
(accuracy loss) is only visible once loans mature and labels arrive, so AUC is
re-measured per month on labelled data. Example: COVID-2020 — 47% of top
features drifted, PSI 0.267, retraining triggered; for the synthetic
2021–2026 inflation years features drift but scores stay stable, so no false
retrain.

**Why use MLflow?**
Every run logs its parameters, metrics and model, so results are reproducible
and comparable (baselines vs tuned model in one table). The registry gives each
model a version and the `champion` alias: serving and retraining refer to the
alias, promotion moves the alias, rollback moves it back. Lineage: each
registered version links to the run and data period that produced it.

**How do you version datasets?**
DVC. Raw and processed files are `dvc add`ed; git stores only the small
`.dvc` pointer files (content hashes), and the data sits in a DVC remote
(local `D:\dvc-storage`, swappable to S3). `git checkout <commit> && dvc pull`
restores the exact data a model was trained on. MLflow runs log the data
period and dataset name, linking model ↔ data.

**Explain blue-green deployment.**
Two identical environments: *blue* serves traffic, *green* gets the new
version. Once green passes health checks, traffic switches to it in one step;
blue stays up, so rollback is switching back. No downtime, instant rollback.
In CreditGuard:
- *Service level* — Railway builds the new container (green) while the old one
  (blue) keeps serving; traffic moves only after `/health` passes
  (`railway.json` healthcheck). A failed build or health check never
  receives traffic.
- *Model level* — champion/challenger: the challenger is trained and scored
  on the same unseen window, and the `champion` alias moves only if every gate
  passes (drift detected, AUC gain ≥ 0.002, stability not worse, AUC ≥ 0.70).
  The old version stays in the registry for rollback.

## Resume point

Designed and deployed an end-to-end MLOps pipeline for loan-default
prediction (LightGBM, AUC 0.868 on unseen months, 38% expected credit loss
avoided) with DVC data versioning, MLflow tracking and registry, FastAPI +
Docker serving, GitHub Actions CI/CD to Railway, Evidently/Prometheus/Grafana
monitoring and drift-triggered automated retraining.
