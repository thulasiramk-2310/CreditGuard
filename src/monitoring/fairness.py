"""Fairness audit: are decisions consistent across groups?

Gender is excluded from the model's features (RBI Fair Practices Code), but a
model can still treat groups differently through correlated features. This
joins the applicant's recorded sex back in *for evaluation only* and compares,
per group: default rate, decline rate, AUC, and the error rates on each side
(recall on defaulters, false declines of good borrowers).

Checks:
- **Disparate impact** (four-fifths rule): lowest group approval rate divided
  by highest must be >= 0.8.
- **Equal opportunity**: recall on defaulters should not differ by > 0.1.
Age is a model feature (RBI requires assessing it), so age bands are reported
for transparency without a pass/fail rule.

Run (default: production model on the last 13 weeks; note the production model
is refit on all weeks, so this window is in-sample for it — pass
``--model models/backtest/model_pipeline.joblib --weeks 61 91`` for an
out-of-sample audit of the 2019 backtest champion):
    python -m src.monitoring.fairness
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from src.config import MODEL_META_FILENAME, MODEL_PIPELINE_PATH, PROJECT_ROOT
from src.features.crms_build import BASE_COLS, load_config

REPORTS_DIR = PROJECT_ROOT / "reports"
DI_MIN, TPR_GAP_MAX = 0.8, 0.1


def group_metrics(y: np.ndarray, proba: np.ndarray, decline: np.ndarray) -> dict:
    pos, neg = y == 1, y == 0
    return {
        "n": int(len(y)),
        "default_rate": float(y.mean()),
        "decline_rate": float(decline.mean()),
        "approval_rate": float(1 - decline.mean()),
        "auc": float(roc_auc_score(y, proba)) if pos.any() and neg.any() else None,
        "recall_defaulters": float(decline[pos].mean()) if pos.any() else None,
        "false_decline_rate": float(decline[neg].mean()) if neg.any() else None,
    }


def audit(groups: pd.Series, y, proba, threshold: float) -> dict:
    y, proba = np.asarray(y), np.asarray(proba)
    decline = proba >= threshold
    per = {str(g): group_metrics(y[m], proba[m], decline[m])
           for g, m in ((g, (groups == g).to_numpy()) for g in sorted(groups.dropna().unique()))}
    approvals = [v["approval_rate"] for v in per.values()]
    recalls = [v["recall_defaulters"] for v in per.values() if v["recall_defaulters"] is not None]
    di = min(approvals) / max(approvals) if max(approvals) > 0 else None
    tpr_gap = max(recalls) - min(recalls) if len(recalls) > 1 else 0.0
    return {
        "groups": per,
        "disparate_impact": di,
        "disparate_impact_pass": di is not None and di >= DI_MIN,
        "recall_gap": tpr_gap,
        "equal_opportunity_pass": tpr_gap <= TPR_GAP_MAX,
    }


def age_band(days_from_birth: pd.Series) -> pd.Series:
    years = -days_from_birth / 365.25
    return pd.cut(years, [0, 25, 35, 45, 60, 120], labels=["<25", "25-34", "35-44", "45-59", "60+"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Fairness audit by sex and age band.")
    ap.add_argument("--model", default=str(MODEL_PIPELINE_PATH))
    ap.add_argument("--weeks", type=int, nargs=2, default=[79, 91])
    ap.add_argument("--sample", type=int, default=100_000)
    args = ap.parse_args()

    model_path = Path(args.model)
    pipe = joblib.load(model_path)
    threshold = json.loads(model_path.with_name(MODEL_META_FILENAME).read_text())["decision_threshold"]

    feats = (pl.scan_parquet(PROJECT_ROOT / load_config()["output"])
             .filter(pl.col("WEEK_NUM").is_between(*args.weeks)).collect())
    if feats.height > args.sample:
        feats = feats.sample(n=args.sample, seed=3)
    # The applicant's own row (num_group1 == 0) in person_1: recorded sex and
    # birth date, used for evaluation only — never as model features.
    applicant = (pl.scan_parquet(PROJECT_ROOT / load_config()["source_dir"] / "train_person_1.parquet")
                 .filter(pl.col("num_group1") == 0)
                 .select("case_id", "sex_738L", pl.col("birth_259D").str.to_date(strict=False).alias("_birth"))
                 .collect())
    feats = feats.join(applicant, on="case_id", how="left").with_columns(
        (pl.col("_birth") - pl.col("date_decision")).dt.total_days().alias("_days_from_birth"))

    X = (feats.drop(BASE_COLS + ["sex_738L", "_birth", "_days_from_birth"])
         .with_columns(pl.col(pl.Boolean).cast(pl.Float32)).to_pandas())
    y = feats["target"].to_numpy()
    proba = pipe.predict_proba(X)[:, 1]

    result = {
        "model": str(model_path), "weeks": args.weeks, "n": len(y), "threshold": threshold,
        "by_sex": audit(feats["sex_738L"].to_pandas(), y, proba, threshold),
        "by_age_band": audit(age_band(feats["_days_from_birth"].to_pandas()).astype(str),
                             y, proba, threshold),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / "fairness_audit.json"
    out.write_text(json.dumps(result, indent=2))

    for name in ("by_sex", "by_age_band"):
        r = result[name]
        if r is None:
            continue
        print(f"\n{name}: disparate impact {r['disparate_impact']:.3f} "
              f"({'pass' if r['disparate_impact_pass'] else 'FAIL'}), recall gap "
              f"{r['recall_gap']:.3f} ({'pass' if r['equal_opportunity_pass'] else 'FAIL'})")
        for g, m in r["groups"].items():
            print(f"  {g:6s} n={m['n']:>6,}  default {m['default_rate']:.3f}  decline "
                  f"{m['decline_rate']:.3f}  AUC {m['auc']:.3f}  recall {m['recall_defaulters']:.3f}  "
                  f"false-decline {m['false_decline_rate']:.3f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
