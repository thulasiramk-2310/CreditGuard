"""Assemble src/api/static/dashboard.json for the demo UI.

Collects *aggregate* results only — model metrics, monthly default rates,
drift summaries, the retraining backtest, the 2021-2026 scenario replay and
the fairness audit. No applicant rows: the training data's license forbids
redistributing it, so only statistics derived from it are published.

Run after training / monitoring jobs:
    python scripts/build_dashboard.py
"""
from __future__ import annotations

import glob
import json
import sqlite3
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "src" / "api" / "static" / "dashboard.json"


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def monthly_default_rate() -> tuple[list[dict], dict[int, str]]:
    lf = pl.scan_parquet(ROOT / "data" / "processed" / "crms_features.parquet").select(
        "MONTH", "WEEK_NUM", "date_decision", "target")
    months = (lf.group_by("MONTH").agg(pl.len().alias("n"), pl.col("target").mean().alias("rate"))
              .sort("MONTH").collect())
    weeks = lf.group_by("WEEK_NUM").agg(pl.col("date_decision").min().alias("d")).collect()
    week_start = {int(w): str(d) for w, d in weeks.iter_rows()}
    return ([{"month": f"{m // 100}-{m % 100:02d}", "applications": int(n), "default_rate": round(float(r), 4)}
             for m, n, r in months.iter_rows()], week_start)


def baselines() -> dict[str, float]:
    db = ROOT / "mlflow.db"
    if not db.exists():
        return {}
    con = sqlite3.connect(db)
    rows = con.execute("""
        select r.name, m.value from runs r join metrics m on m.run_uuid = r.run_uuid
        where r.name like 'crms-baseline-%' and m.key = 'auc' order by r.start_time desc""").fetchall()
    out: dict[str, float] = {}
    for name, auc in rows:
        out.setdefault(name.replace("crms-baseline-", ""), round(auc, 4))
    return out


def drift_summaries(week_start: dict[int, str]) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(REPORTS / "drift_*.json"))):
        d = json.loads(Path(f).read_text())
        fd = d["feature_drift"]
        drifted = sorted(((c, v) for c, v in fd["columns"].items() if v["drifted"]),
                         key=lambda cv: -cv[1]["value"])[:8]
        rw, cw = d.get("reference_weeks"), d.get("current_weeks")
        out.append({
            "reference": f"{week_start.get(rw[0])} .. {week_start.get(rw[1])}" if rw else None,
            "current": f"{week_start.get(cw[0])} .. {week_start.get(cw[1])}" if cw else None,
            "features_checked": fd["n_columns"], "features_drifted": fd["n_drifted"],
            "drift_share": round(fd["drift_share"], 3), "score_psi": round(d["score_psi"], 3),
            "psi_level": d["score_psi_level"],
            "mean_score_reference": round(d["mean_score_reference"], 4),
            "mean_score_current": round(d["mean_score_current"], 4),
            "retrain_triggered": d["drift_detected"],
            "top_drifted": [{"feature": c, "method": v["method"], "value": round(v["value"], 3)}
                            for c, v in drifted],
        })
    return out


def main() -> None:
    meta = load(ROOT / "models" / "model_meta.json") or {}
    months, week_start = monthly_default_rate()
    backtest = load(REPORTS / "backtest_retrain.json")
    keep = ("auc", "gini_stability", "precision", "recall", "f1")
    dashboard = {
        "data": {
            "source": "Home Credit - Credit Risk Model Stability (Kaggle, 2024)",
            "period": "2019-01-01 .. 2020-10-05",
            "applications": sum(m["applications"] for m in months),
            "features": 481,
            "excluded_protected": ["gender_992L", "sex_738L", "language1_981M"],
            "monthly": months,
        },
        "model": {
            "type": meta.get("model_type"), "params": meta.get("params"),
            "train_period": meta.get("train_period"), "holdout_period": meta.get("holdout_period"),
            "threshold": meta.get("decision_threshold"),
            "holdout": meta.get("holdout_metrics"), "stability": meta.get("holdout_stability"),
            "overfit": meta.get("overfit_check"), "auc_by_month": meta.get("holdout_auc_by_month"),
            "baselines_cv_auc": baselines(),
        },
        "business": load(REPORTS / "business_kpis.json"),
        "drift": drift_summaries(week_start),
        "backtest": backtest and {
            "decision": backtest["decision"],
            "eval_period": f"{week_start.get(backtest['eval_weeks'][0])} .. "
                           f"{week_start.get(backtest['eval_weeks'][1])}",
            "drift_feature_share": round(backtest["drift"]["feature_drift_share"], 3),
            "drift_score_psi": round(backtest["drift"]["score_psi"], 3),
            "champion": {k: round(backtest["champion"][k], 4) for k in keep},
            "challenger": {k: round(backtest["challenger"][k], 4) for k in keep},
            "rules": {"min_auc_gain": 0.002, "stability_tolerance": 0.01, "auc_floor": 0.70},
        },
        "simulation": {
            "years": load(REPORTS / "simulation_2021_2026.json"),
            "scenario": yaml.safe_load((ROOT / "config" / "synthetic_rbi.yaml").read_text())["years"],
        },
        "fairness": {
            "production_in_sample": load(REPORTS / "fairness_audit.json"),
            "backtest_out_of_sample": load(REPORTS / "fairness_audit_backtest_outofsample.json"),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dashboard, indent=1, default=str))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
