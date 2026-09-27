"""Replay synthetic 2021-2026 years through monitoring (SIMULATION ONLY).

For each scenario year from ``src.data.synthetic``: score the batch with the
champion, run the Phase 5 drift check against the real 2020-H2 reference, and
record what production would have seen — score PSI, share of drifted top
features, decline rate, AUC on the batch's (real) labels, and whether the
Phase 6 retraining trigger would fire.

No model is trained on synthetic rows: this exercises the monitoring and
trigger logic, it does not produce a model.

Run (writes reports/simulation_2021_2026.{json,md}):
    python -m src.pipelines.simulate
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import polars as pl

from src.config import MODEL_META_PATH, MODEL_PIPELINE_PATH, PROJECT_ROOT
from src.data.synthetic import generate, load_config
from src.features.crms_build import BASE_COLS
from src.features.crms_build import load_config as load_feature_config
from src.models.metrics import compute_metrics
from src.monitoring.drift import check_drift

REPORTS_DIR = PROJECT_ROOT / "reports"


def to_X(df: pl.DataFrame):
    drop = [c for c in BASE_COLS + ["is_synthetic", "synthetic_year"] if c in df.columns]
    return df.drop(drop).with_columns(pl.col(pl.Boolean).cast(pl.Float32)).to_pandas()


def main() -> None:
    cfg = load_config()
    pipeline = joblib.load(MODEL_PIPELINE_PATH)
    threshold = json.loads(Path(MODEL_META_PATH).read_text())["decision_threshold"]

    lo, hi = cfg["base_weeks"]
    base = (pl.scan_parquet(PROJECT_ROOT / load_feature_config()["output"])
            .filter(pl.col("WEEK_NUM").is_between(lo, hi)).collect())
    reference = base.sample(n=min(cfg["rows_per_year"], base.height), seed=7)
    ref_X = to_X(reference)
    batches = generate(cfg, base=base)

    rows = []
    for year, batch in batches.items():
        X = to_X(batch)
        y = batch["target"].to_pandas()
        drift = check_drift(pipeline, ref_X, X, html_path=REPORTS_DIR / f"simulation_drift_{year}.html")
        proba = pipeline.predict_proba(X)[:, 1]
        m = compute_metrics(y, proba, threshold=threshold)
        rows.append({
            "year": year,
            "default_rate": float(y.mean()),
            "decline_rate": float((proba >= threshold).mean()),
            "auc": m["auc"],
            "recall": m["recall"],
            "score_psi": drift["score_psi"],
            "psi_level": drift["score_psi_level"],
            "feature_drift_share": drift["feature_drift"]["drift_share"],
            "retrain_triggered": drift["drift_detected"],
        })
        r = rows[-1]
        print(f"{year}: default {r['default_rate']:.3f}  decline {r['decline_rate']:.3f}  "
              f"AUC {r['auc']:.4f}  PSI {r['score_psi']:.3f} ({r['psi_level']})  "
              f"features drifted {r['feature_drift_share']:.0%}  retrain={r['retrain_triggered']}")

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "simulation_2021_2026.json").write_text(json.dumps(rows, indent=2))
    lines = ["| Year | Default rate | Decline rate | AUC | Score PSI | Top features drifted | Retrain triggered |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['year']} | {r['default_rate']:.2%} | {r['decline_rate']:.1%} | {r['auc']:.3f} | "
              f"{r['score_psi']:.3f} ({r['psi_level']}) | {r['feature_drift_share']:.0%} | "
              f"{'yes' if r['retrain_triggered'] else 'no'} |" for r in rows]
    (REPORTS_DIR / "simulation_2021_2026.md").write_text(
        "Synthetic scenario years (simulation only; see config/synthetic_rbi.yaml)\n\n"
        + "\n".join(lines) + "\n")
    print(f"wrote {REPORTS_DIR / 'simulation_2021_2026.md'}")


if __name__ == "__main__":
    main()
