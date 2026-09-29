# CreditGuard-MLOps

Loan-default risk service with a full MLOps lifecycle. A lender sends an
application; the API returns the probability of default, an APPROVE/DECLINE
decision and the top reasons (SHAP). Around it: versioned data (DVC), tracked
experiments and a model registry (MLflow), CI/CD (GitHub Actions → Railway),
drift monitoring (Evidently, Prometheus, Grafana) and drift-triggered
champion/challenger retraining.

**Production model:** LightGBM on Home Credit's 2019–2020 data (1.53M loan
decisions) — **AUC 0.868 on unseen future months**, train/unseen gap 0.017.
**Business impact** on those months: 38% of expected credit loss avoided at a
96.7% approval rate (default rate in the approved book 2.1% → 1.5%).
Full results for review: [`docs/RESULTS.md`](docs/RESULTS.md); how the project
maps to the assignment brief and interview questions:
[`docs/BRIEF.md`](docs/BRIEF.md).

**Live API:** https://creditguard-production-0556.up.railway.app — interactive docs at
[`/docs`](https://creditguard-production-0556.up.railway.app/docs), health at `/health`,
Prometheus metrics at `/metrics`. Deployed by CI on every push to `main`.

| Phase | Status |
|---|---|
| 0 Setup — repo, env, DVC, MLflow | done |
| 1 Data layer — validation, feature pipeline | done |
| 2 Training — baselines, Optuna, out-of-time validation, MLflow registry | done |
| 3 Serving — FastAPI `/predict` `/health` `/metrics`, Docker | done |
| 4 CI/CD — tests → image check → Railway, verified model download | done |
| 5 Monitoring — drift (Evidently + PSI), Prometheus, Grafana, alerts, fairness audit | done |
| 6 Retraining — drift-triggered, promote only on AUC gain; backtested on COVID-2020 | done |

## Demo UI

Open the service root — https://creditguard-production-0556.up.railway.app — for a
web UI served by the API itself (`src/api/static/index.html`):

| Tab | Shows |
|---|---|
| Score an applicant | plain-language form + example profiles → probability, APPROVE/DECLINE, SHAP reasons, live what-if chart |
| How it works | pipeline diagram + animated replay of the MLOps loop on real results |
| Model | AUC on unseen months, overfitting check, baseline comparison |
| Data & drift | monthly volumes/default rates (COVID shift), drift reports, live traffic |
| Retraining | champion vs challenger backtest and promotion gates |
| 2021–2026 simulation | scenario years replayed through monitoring |
| Fairness | audit by sex and age band |

The form maps to the model's most important features (`src/api/simple.py`,
`POST /predict/simple`); the dashboards read `src/api/static/dashboard.json`,
built from aggregate reports by `python scripts/build_dashboard.py` (no
applicant rows — the data license forbids redistribution).

## Quick start

```bash
pip install -r requirements.txt
pytest                                   # 58 hermetic tests, no data needed
python -m src.features.crms_build        # features from data/raw/crms (see below)
python -m src.models.train_crms          # train, out-of-time eval, register
uvicorn src.api.app:app                  # serve on :8000
GRAFANA_ADMIN_PASSWORD=<pick> docker compose up -d --build   # API + Prometheus + Grafana
```

## Repo layout

```
src/data/        loading, schema validation, synthetic scenario years (simulation only)
src/features/    feature pipelines: 2018 tables (pipeline.py) and 2019-2020 builder (crms_build.py)
src/models/      training (train_crms.py = production), metrics, threshold calibration
src/api/         FastAPI app, model service, Prometheus metrics
src/monitoring/  drift (Evidently + PSI), fairness audit
src/pipelines/   retraining loop, promotion rule, backtest, scenario replay
config/          feature specs, RBI scenario assumptions
monitoring/      Prometheus config + alert rules, Grafana dashboard
scripts/         model publish / verified fetch for deployment
tests/           pytest suite (synthetic fixtures)
docs/            RESULTS.md — results for review
data/, models/   DVC-tracked / gitignored — never committed
```

The sections below document each phase in order. Phases 0–1 describe the
original 2018 Home Credit data; the production path is in
"Production data — Home Credit 2019–2020".

## Environment setup

Python 3.11 recommended.

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux (bash)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the tests (offline, no dataset needed)

```bash
pytest
```
The suite uses a synthetic Home-Credit-shaped dataset (`tests/conftest.py`), so it passes before the real data is pulled.

---

## Phase 0 — Setup (network operations)

> These steps hit the network / require credentials. Run them once your Kaggle
> credentials are in place. `dvc` and `kaggle` are installed by `requirements.txt`.

### 1. Initialize git + DVC
```bash
git init
dvc init
git commit -m "chore: scaffold CreditGuard-MLOps"
```

### 2. Configure a local DVC remote (swap to S3 later)
```bash
# Local remote one directory up from the repo
dvc remote add -d localremote ../dvc-storage
git add .dvc/config && git commit -m "chore: add local DVC remote"

# --- Later: switch to S3 ---
# dvc remote add -d s3remote s3://your-bucket/creditguard
# dvc remote modify s3remote region <region>
```

### 3. MLflow local tracking
Tracking URI and experiment name are set in `src/config.py`:
- Backend store: `sqlite:///mlflow.db`
- Artifacts: `./mlruns`

Launch the UI when you want to inspect runs:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 4. Pull the Home Credit Default Risk dataset via Kaggle API

**Prerequisite (one-time):** create a Kaggle API token
(<https://www.kaggle.com/settings> → *Create New Token*) and place `kaggle.json`:
- Windows: `%USERPROFILE%\.kaggle\kaggle.json`
- macOS/Linux: `~/.kaggle/kaggle.json` (then `chmod 600 ~/.kaggle/kaggle.json`)

You must also accept the competition rules on the Kaggle competition page.

```bash
# Download + unzip the competition data into data/raw/
kaggle competitions download -c home-credit-default-risk -p data/raw/
cd data/raw && unzip -o home-credit-default-risk.zip && cd ../..

# Track the large raw files with DVC (never committed to git)
dvc add data/raw/application_train.csv \
        data/raw/application_test.csv \
        data/raw/bureau.csv \
        data/raw/previous_application.csv
git add data/raw/*.dvc data/raw/.gitignore
git commit -m "data: track raw Home Credit tables with DVC"
dvc push
```

---

## Phase 1 — Data Layer

Build processed datasets and the serialized feature pipeline:
```bash
python -m src.features.build_features
```
Outputs `data/processed/{train,test}.csv` and `models/feature_pipeline.joblib`.

Version the processed data:
```bash
dvc add data/processed/train.csv data/processed/test.csv
git add data/processed/*.dvc data/processed/.gitignore
git commit -m "data: track processed datasets with DVC"
dvc push
```

### Design guarantees (enforced by `tests/`)
- The feature pipeline is **joblib-serializable** and identical at train & inference.
- **SMOTE runs on training folds only** (inside the imblearn training pipeline),
  never on validation/test — no leakage.
- Schema validation (`src/data/validate.py`) **fails loudly** on drift.
- No NaNs survive preprocessing; unseen categories fall back to the target prior.

---

## Phase 2 — Model Training

```bash
python -m src.models.train                  # all models, tune the winner, register it
python -m src.models.train --sample 20000   # fast smoke run
```
Cross-validates LogReg / RF / XGBoost / LightGBM on the enriched application
table (bureau + previous_application aggregates, `config/features.yaml`), tunes
the best with Optuna, logs every run to MLflow, registers the winner as
`creditguard-default-model`, and saves `models/model_pipeline.joblib`.

Training also picks the decision threshold: the cut that maximizes F1 on
out-of-fold predictions from the training split (the holdout is not used to
choose it). The threshold and holdout metrics are saved to
`models/model_meta.json`, which the API reads at startup.

To tune the threshold of an already-trained model without retraining:
```bash
python -m src.models.calibrate
```

Current model: LightGBM, holdout AUC 0.772.

---

## Phase 3 — Serving

### Local
```bash
uvicorn src.api.app:app --reload
```
- `GET /health` — model status, feature count, threshold
- `POST /predict` — `{"applicant": {column: value, ...}}` → default probability,
  APPROVE/DECLINE decision (tuned threshold), LOW/MEDIUM/HIGH risk band,
  top SHAP risk/protective factors.
  Missing columns are imputed, so partial records are accepted.

Interactive docs: <http://localhost:8000/docs>

### Docker
The image bakes in `models/model_pipeline.joblib` and `models/model_meta.json`, so train first.
```bash
docker build -t creditguard-api .
docker run -p 8000:8000 creditguard-api
```
`requirements-serve.txt` pins runtime libraries to the training versions — the
model is a pickle, so they must match. The container honours `PORT` (Railway)
and `MODEL_PATH` (serve a mounted artifact without rebuilding).

---

## Production data — Home Credit 2019–2020

The production model trains on Home Credit's **Credit Risk Model Stability**
data (Kaggle, 2024): 1,526,659 loan decisions from 2019-01-01 to 2020-10-05,
3.1% default rate, 15 tables / 32 parquet shards.

> **License:** the competition rules say *"Competition Use Only"* and forbid
> sharing the data with anyone who has not accepted them. Keep it on this
> machine: local DVC remote only, never a cloud remote, never in an image or
> repository.

### Get the data
Accept the rules on the competition page, then download the training parquet
files (≈1.3 GB) into `data/raw/crms/`:
```bash
kaggle competitions download -c home-credit-credit-risk-model-stability \
    -f parquet_files/train/<file>.parquet -p data/raw/crms
```

### Build features
```bash
python -m src.features.crms_build
```
Driven by `config/crms_features.yaml`. Collapses all tables to one row per
application (≈480 features) in about a minute using polars:
- dates → days relative to the decision date;
- history tables → per-application max/mean, min/max dates, distinct counts;
- protected attributes excluded (`gender_992L`, `sex_738L`, `language1_981M`)
  per the RBI Fair Practices Code; near-empty and constant columns dropped.

### Train
```bash
python -m src.models.train_crms
```
- **Out-of-time validation:** the last 13 weeks (Jul–Oct 2020) are held out
  from selection, tuning and threshold choice.
- Reports AUC and Home Credit's **gini stability** score (ranking power week by
  week, penalizing decay).
- No SMOTE on this data (does not fit in memory at 1.2M rows); tree models keep
  missing values as NaN.
- Refits on all weeks, registers in MLflow, writes `models/model_pipeline.joblib`
  and `models/model_meta.json`.

---

## Phase 4 — CI/CD

`.github/workflows/ci.yml` runs on every push and pull request:

1. **test** — installs `requirements-dev.txt` (serving stack + test tools) and
   runs the hermetic pytest suite (synthetic fixtures; no data, no model).
2. **train** — `scripts/ci_train.py`: validates a synthetic Home-Credit-shaped
   dataset, trains logistic regression, random forest and LightGBM with
   leakage-safe CV, compares them in MLflow, registers the best and checks the
   registered model reloads with identical predictions; fails below AUC 0.70.
   The production model itself is trained offline on the licensed data and
   shipped through the pinned release below.
3. **docker** — builds the image without a model and checks that the container
   starts, `/health` answers, and `/predict` refuses cleanly with 503.
4. **deploy** (push to `main` only) — `railway up` with the `RAILWAY_TOKEN`
   secret; skipped when the secret is not set.

### Shipping the model
The model is not in git. Publish it as a GitHub Release; this also writes
`deploy/model.lock.json` (release tag + SHA-256):
```bash
gh auth login
python scripts/publish_model.py
git add deploy/model.lock.json && git commit -m "deploy: model <tag>" && git push
```
On push, the CI deploy job downloads exactly that release with the workflow's
own token, **verifies the SHA-256**, stages it in `deploy/`, and runs
`railway up`; `scripts/fetch_model.py` re-verifies it inside the image build
(a pickle from an unverified source can run arbitrary code). No Railway
variables or extra tokens are needed.

GitHub settings: secret `RAILWAY_TOKEN` (a Railway **project** token), variable
`RAILWAY_SERVICE` (the service name, e.g. `CreditGuard`), and an environment
named `production`.

---

## Phase 5 — Monitoring

### Drift reports (Evidently + PSI)
```bash
python -m src.monitoring.drift --reference-weeks 0 25 --current-weeks 79 91
```
Compares a reference window with a current window of applications and writes
`reports/drift_<time>.html` (Evidently) and `.json`:
- **feature drift** on the model's 30 most important features (drift in unused
  columns is noise); dataset drift when ≥30% of them drift;
- **score drift**: PSI of predicted default probabilities (<0.10 stable,
  0.10–0.25 moderate, >0.25 major).

`drift_detected` is true on dataset drift or major score PSI — the trigger for
Phase 6 retraining.

### Live metrics (Prometheus + Grafana)
`GET /metrics` exports request rate/latency, the default-probability
distribution (live score drift), APPROVE/DECLINE counts (decline-rate drift),
and the share of model features missing per request (data quality).

```bash
GRAFANA_ADMIN_PASSWORD=<choose one> docker compose up -d --build
```
- Grafana `http://localhost:3000` → dashboard **CreditGuard** (provisioned)
- Prometheus `http://localhost:9090` → alert rules in
  `monitoring/prometheus/alerts.yml`: model not loaded, error rate >5%, p95
  latency >500 ms, decline rate outside 5–35%, median request missing >50% of
  features.

A test keeps the dashboard and alert rules in sync with the metrics the API
actually exports.

---

## Phase 6 — Automated retraining

```bash
python -m src.pipelines.retrain --eval-weeks 79 91 --reference-weeks 40 65
```
One pass of the retraining loop:
1. **Drift check** (Phase 5) between the champion's reference window and the
   newest labelled window. No drift → stop (override with `--force`).
2. **Challenger** retrained on all labelled weeks before the evaluation window,
   with the champion's tuned hyperparameters; threshold from out-of-fold
   predictions. `--train-sample` caps rows for laptop memory.
3. **Head-to-head** on the same unseen, most recent window.
4. **Promote** only if AUC improves by ≥ `--min-gain` (0.002), gini stability
   does not drop by more than `--stability-tol` (0.01), and AUC ≥ 0.70.
   Promotion archives the old model to `models/archive/`, installs the new one,
   and registers it in MLflow with alias **`champion`**.

Each run writes `reports/retrain_<time>.json` (drift, both models' metrics,
decision + reason) and an MLflow run named `retrain-promoted` / `retrain-rejected`.
`--dry-run` evaluates without promoting.

### Automated weekly run (no human steps)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\schedule_retrain.ps1   # register (Sunday 02:00)
python -m src.pipelines.auto_retrain --plan-only                       # what it would do now
```
Windows Task Scheduler runs `src.pipelines.auto_retrain` every week (the
training data may not leave this machine, so the job runs where the data is;
missed runs start when the laptop is next on):
1. **New data?** Compares the newest labelled week with the champion's
   `trained_through_week` and the last week already checked; fewer than 4 new
   labelled weeks → skip.
2. **Plans the windows itself:** evaluation = newest 13 unseen weeks, drift
   reference = last 26 weeks the champion trained on.
3. **Runs the loop above:** drift → challenger → head-to-head → gates.
4. **Ships a promotion:** publishes a GitHub Release, commits only
   `deploy/model.lock.json` and pushes; CI tests, builds and deploys it.

Logs: `logs/auto_retrain.log`; decision records: `reports/auto_retrain_*.json`;
a lock file prevents overlapping runs. Replay on history (never promotes):
`python -m src.pipelines.auto_retrain --champion-path models/backtest/model_pipeline.joblib --as-of-week 73`
→ drift 47% → challenger AUC 0.8388 vs 0.8355 → promoted.
