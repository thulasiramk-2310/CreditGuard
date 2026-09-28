# CreditGuard-MLOps — Results

Loan-default risk service: a lender sends an application, the API returns the
probability of default, an APPROVE/DECLINE decision and the top reasons (SHAP).
Around it: versioned data, tracked experiments, CI/CD, drift monitoring and
drift-triggered retraining.

**Live API:** https://creditguard-production-0556.up.railway.app (`/docs`, `/health`, `/predict`, `/metrics`)
— served by the v5 model from a checksum-verified release; 20 live out-of-time
applications scored correctly with SHAP reasons.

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

### Business KPIs (`python -m src.models.business`)
Same holdout, same threshold, model fit on the train period only (it
reproduces the holdout AUC 0.8683). Compared with approving everyone.
Assumptions: loss given default 45% of the loan (Basel foundation-IRB,
senior unsecured), lifetime margin 8% on a good loan; amounts are the
dataset's anonymised currency units.

| KPI | Value |
|---|---|
| Approval rate | 96.7% |
| Default rate, all → approved book | 2.11% → 1.47% |
| Defaulters declined | 32.6% |
| Good customers wrongly declined | 2.7% |
| Expected credit loss, approve all → model | 91.4M → 56.4M (**38.3% avoided**) |
| Margin forgone on declined good customers | 21.1M |
| **Net benefit** | **13.9M** (≈97k per 1,000 applications) |
| Accuracy (reference only; 2% default rate) | 95.9% |

Loss avoided (38%) is above recall (33%): the model catches larger defaulted
loans more often than small ones.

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
monitor, not tuned away.

Out-of-sample confirmation (2019 backtest champion on all of 2020, never seen):
sex — approval ratio **0.998**, recall gap **0.053** (pass); age — approval
ratio 0.840 (pass), recall gap 0.209 (fail), false declines 17.7% for under-25
vs 4.2% for 60+. Same pattern, so it is a real property of the data, not an
artefact of in-sample scoring. Reports: `reports/fairness_audit*.json`.

## Drift monitoring (`python -m src.monitoring.drift`)

| Reference → current | Top-30 features drifted | Score PSI | Mean score |
|---|---|---|---|
| 2019 H1 → 2020 Jul–Oct | 21/30 (70%) | 0.123 moderate | 0.027 → 0.022 |
| 2020 Jan–Mar → 2020 Jul–Oct | 10/29 (34%) | **0.267 major** | 0.044 → 0.022 |

Both trigger retraining (`drift_detected`). The second is the COVID shock:
lenders tightened approvals and average risk halved.

## Retraining backtest (`python -m src.pipelines.backtest`)

The production model is trained on every labelled week, so the Phase 6 loop is
proven on real history instead: a champion trained on **2019 only** faces the
**COVID shock (Mar–May 2020)**.

| Step | Result |
|---|---|
| Drift check (2019 H2 → Mar–May 2020) | 47% of top features drifted, score PSI 0.047 → **retrain triggered** |
| Challenger | trained on everything before March 2020 (300k rows) |
| Head-to-head on Mar–May 2020 | champion AUC 0.8355 / stability 0.625 vs challenger **0.8388 / 0.637** |
| Decision | **promoted** (+0.0033 AUC ≥ +0.002 gate, stability not worse) |

The gate also rejects: on a 50k-row smoke run the challenger lost by 0.0019 AUC
and the champion was kept. Peak memory 5.4 GB (8 cores, low priority).

## 2021–2026 scenario replay (`python -m src.pipelines.simulate`) — simulation only

No labelled consumer-loan data exists publicly after 2020, so each year
resamples real 2020-H2 applications and applies RBI-anchored scenario shifts
(`config/synthetic_rbi.yaml`: CPI inflation on amounts, delinquency stress,
default-rate multipliers). Never used for training.

| Year | Default rate | Decline rate | Score PSI | Top features drifted | Retrain |
|---|---|---|---|---|---|
| 2021 | 2.7% | 3.2% | 0.002 | 0% | no |
| 2022 | 2.1% | 2.9% | 0.001 | 14% | no |
| 2023 | 2.3% | 3.1% | 0.001 | 14% | no |
| 2024 | 2.9% | 3.2% | 0.004 | 18% | no |
| 2025 | 2.6% | 3.6% | 0.002 | 21% | no |
| 2026 | 2.5% | 3.3% | 0.002 | 18% | no |

Reading: feature drift grows with inflation (amount features), but scores stay
stable because the model ranks on payment behaviour, not rupee levels — so the
trigger correctly does not fire on price-level drift alone, while the real
COVID shift above did trigger it. (AUC in this replay is in-sample and not a
performance measure.)

## Engineering

- 58 tests, all passing (hermetic: synthetic fixtures, no data/model needed in CI)
- CI: tests → Docker build + container health check → Railway deploy (live, auto on push)
- Model shipped via GitHub Release, verified by SHA-256 at build (pickle safety)
- Prometheus `/metrics` + Grafana dashboard + 5 alert rules (`docker compose up`)
- Everything logged to MLflow; data versioned with DVC (local remote)
