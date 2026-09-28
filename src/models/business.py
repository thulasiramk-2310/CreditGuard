"""Business KPIs for the production model on the out-of-time holdout.

ML metrics (AUC, F1) say how well the model ranks; a lender asks what the
decision rule does to the loan book. The champion configuration, fit on the
train period, scores the holdout months it never saw, applies the tuned
threshold, and the result is compared
with the "approve everyone" policy:

- approval rate, and default rate inside the approved book
- defaults caught (declined bad loans) and good customers wrongly declined
- expected credit loss: LGD x loan amount for every approved default
- margin forgone on declined good customers
- net benefit per 1,000 applications

LGD and margin are stated assumptions (Basel foundation-IRB LGD for senior
unsecured exposures; a conservative lifetime net margin), not estimates.

Run:
    python -m src.models.business
"""
from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import polars as pl
from sklearn.metrics import accuracy_score, roc_auc_score

from src.config import MODEL_META_PATH, PROJECT_ROOT

LGD = 0.45       # loss given default, share of the loan amount
MARGIN = 0.08    # lifetime net margin earned on a good loan, share of amount
AMOUNT_COL = "credamount_770A"
OUT = PROJECT_ROOT / "reports" / "business_kpis.json"


def business_kpis(y, proba, amount, threshold: float,
                  lgd: float = LGD, margin: float = MARGIN) -> dict:
    y = np.asarray(y).astype(bool)
    amount = np.nan_to_num(np.asarray(amount, float), nan=np.nanmedian(amount))
    approve = np.asarray(proba) < threshold
    n = len(y)

    loss_all = lgd * amount[y].sum()               # approve-everyone policy
    loss_model = lgd * amount[approve & y].sum()
    margin_lost = margin * amount[~approve & ~y].sum()
    net = (loss_all - loss_model) - margin_lost
    return {
        "applications": int(n),
        "assumptions": {"lgd": lgd, "margin": margin, "threshold": threshold},
        "accuracy": float(accuracy_score(y, ~approve)),
        "approval_rate": float(approve.mean()),
        "default_rate_all": float(y.mean()),
        "default_rate_approved": float(y[approve].mean()),
        "defaults_caught": float((~approve & y).sum() / y.sum()),
        "good_customers_declined": float((~approve & ~y).sum() / (~y).sum()),
        "expected_loss_approve_all": float(loss_all),
        "expected_loss_model": float(loss_model),
        "loss_avoided": float(loss_all - loss_model),
        "loss_avoided_share": float((loss_all - loss_model) / loss_all),
        "margin_forgone": float(margin_lost),
        "net_benefit": float(net),
        "net_benefit_per_1000_apps": float(net / n * 1000),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lgd", type=float, default=LGD)
    ap.add_argument("--margin", type=float, default=MARGIN)
    args = ap.parse_args()
    # Training imports (MLflow, Optuna) stay local so business_kpis() is
    # importable in the light CI test environment.
    from src.features.crms_build import load_config
    from src.features.pipeline import build_training_pipeline, split_feature_columns
    from src.models.train import make_estimator
    from src.models.train_crms import load_weeks, pipe_kw, to_xy

    meta = json.loads(MODEL_META_PATH.read_text())
    # Same split as training. The saved production model was refit on every
    # week, holdout included, so scoring the holdout with it would be
    # in-sample: refit the same configuration on the train period instead.
    max_week = pl.scan_parquet(PROJECT_ROOT / load_config()["output"]) \
        .select(pl.col("WEEK_NUM").max()).collect().item()
    cut = max_week - meta["holdout_weeks"] + 1
    X_tr, y_tr, _ = to_xy(load_weeks(hi=cut - 1))
    num, cat = split_feature_columns(X_tr)
    model = build_training_pipeline(num, cat, make_estimator(meta["model_type"], meta["params"]),
                                    **pipe_kw(meta["model_type"]))
    model.fit(X_tr, y_tr)
    del X_tr, y_tr
    gc.collect()
    X, y, _ = to_xy(load_weeks(cut, max_week))
    proba = model.predict_proba(X)[:, 1]
    print(f"holdout AUC {roc_auc_score(y, proba):.4f} (training run reported "
          f"{meta['holdout_metrics']['auc']:.4f})")

    kpis = business_kpis(y, proba, X[AMOUNT_COL], meta["decision_threshold"], args.lgd, args.margin)
    kpis["holdout_period"] = meta["holdout_period"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(kpis, indent=1))
    for k, v in kpis.items():
        print(f"  {k}: {v}")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
