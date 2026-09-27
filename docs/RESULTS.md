# CreditGuard-MLOps — Results

Loan-default risk service: a lender sends an application, the API returns the
probability of default, an APPROVE/DECLINE decision and the top reasons (SHAP).
Around it: versioned data, tracked experiments, CI/CD, drift monitoring and
drift-triggered retraining.

## Data

| | |
|---|---|
| Source | Home Credit — *Credit Risk Model Stability* (Kaggle, 2024) |
| Period | loan decisions 2019-01-01 → 2020-10-05 |
| Size | 1,526,659 applications, 15 tables / 32 parquet shards (~245M rows) |
| Default rate | 3.14% (2.6% → 4.7% late 2019, ~2.1% after COVID tightening) |
| License | competition use only — data stays on this machine (local DVC remote) |

Features: 481 per application (`config/crms_features.yaml`) — history tables
aggregated per applicant, dates as days relative to the decision.
**Excluded:** `gender_992L`, `sex_738L`, `language1_981M` (RBI Fair Practices
Code: no discrimination on sex, caste, religion; language is a proxy).

## Model — `creditguard-default-model` v5 (MLflow alias `champion`)

LightGBM, 400 trees, depth 8, `min_child_samples` 198, row/column bagging,
L2 = 9.3 — chosen by 15 Optuna trials (3-fold CV) after a baseline comparison:

| Baseline (CV on 300k train-period rows) | AUC |
|---|---|
| Logistic regression | 0.808 |
| XGBoost | 0.811 |
| **LightGBM** | **0.830** → 0.839 tuned |

### Out-of-time evaluation
Trained on 2019-01 → 2020-07-06; tested on **2020-07-07 → 2020-10-05**
(142,952 applications never seen by selection, tuning or threshold choice).

| Metric | Value |
|---|---|
| AUC | **0.868** |
| Gini stability (Home Credit metric) | 0.712 (mean gini 0.728, slope +0.004, weekly σ 0.032) |
| AUC by month | Jul 0.853 · Aug 0.872 · Sep 0.869 · Oct 0.878 |
| Decision threshold | 0.121 (max F1 on out-of-fold predictions) |
| At threshold | precision 0.206, recall 0.326, F1 0.252 |

### Overfitting check
| AUC | |
|---|---|
| on its own training rows | 0.886 |
| out-of-fold (train period) | 0.845 |
| unseen future weeks | 0.868 |
| **gap train − unseen** | **+0.017** (flag above 0.05) |

With default settings on a small sample the same check flagged +0.156;
regularization (`min_child_samples`, bagging, L2) closed it.

### Serving parity
Single JSON requests score **identically** to batch scoring (max difference
0.0 over 500 applications) — including missing fields sent as `null`.

## Fairness audit (`python -m src.monitoring.fairness`)

| Group | Approval-rate ratio (≥ 0.8) | Recall gap (≤ 0.1) |
|---|---|---|
| Sex (F/M) | **0.993 pass** | **0.047 pass** |
| Age band | 0.909 pass | **0.217 fail** |

Age finding: the model catches 49% of defaulters under 25 but 27% of those
aged 60+, and declines 7.4% of good under-25 borrowers vs 0.7% of 60+. Age is a
legitimate input (RBI requires assessing it); older applicants default rarely
(1.3%), which makes them harder to rank. Reported as a known limitation to
monitor, not tuned away. (Window is in-sample for the production model; see the
backtest section for out-of-sample numbers.)

## Drift monitoring (`python -m src.monitoring.drift`)

| Reference → current | Top-30 features drifted | Score PSI | Mean score |
|---|---|---|---|
| 2019 H1 → 2020 Jul–Oct | 21/30 (70%) | 0.123 moderate | 0.027 → 0.022 |
| 2020 Jan–Mar → 2020 Jul–Oct | 10/29 (34%) | **0.267 major** | 0.044 → 0.022 |

Both trigger retraining (`drift_detected`). The second is the COVID shock:
lenders tightened approvals and average risk halved.

## Retraining backtest (`python -m src.pipelines.backtest`)

_Filled in below after the run._

## 2021–2026 scenario replay (`python -m src.pipelines.simulate`)

_Filled in below after the run._

## Engineering

- 58 tests (hermetic: synthetic fixtures, no data/model needed in CI)
- CI: tests → Docker build + container health check → Railway deploy
- Model shipped via GitHub Release, verified by SHA-256 at build (pickle safety)
- Prometheus `/metrics` + Grafana dashboard + 5 alert rules (`docker compose up`)
- Everything logged to MLflow; data versioned with DVC (local remote)
