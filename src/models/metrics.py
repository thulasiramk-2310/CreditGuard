"""Classification metrics for CreditGuard-MLOps.

AUC is the primary model-selection metric (threshold-independent and robust to
the ~8% class imbalance). Precision / recall / F1 are reported at a decision
threshold for operational interpretability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true, y_proba, *, threshold: float = 0.5
) -> dict[str, float]:
    """Return AUC, average precision, and precision/recall/F1 at ``threshold``.

    ``y_proba`` is the predicted probability of the positive (default) class.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "auc": float(roc_auc_score(y_true, y_proba)),
        "average_precision": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def gini_stability(week, y_true, y_proba) -> dict[str, float]:
    """Home Credit's stability score: rewards ranking power that holds over time.

    Gini (2*AUC - 1) is computed per week, then
    ``mean(gini) + 88 * min(0, slope) - 0.5 * std(residuals)``, where slope and
    residuals come from a linear fit of gini against week. A model that decays
    week by week or swings between weeks scores lower than its average gini.
    Weeks with only one class are skipped (AUC undefined).
    """
    frame = pd.DataFrame({"week": week, "y": y_true, "p": y_proba})
    weeks, ginis = [], []
    for w, g in frame.groupby("week"):
        if g["y"].nunique() == 2:
            weeks.append(w)
            ginis.append(2 * roc_auc_score(g["y"], g["p"]) - 1)
    weeks, ginis = np.asarray(weeks, float), np.asarray(ginis)
    slope, intercept = np.polyfit(weeks, ginis, 1)
    residuals = ginis - (slope * weeks + intercept)
    score = ginis.mean() + 88.0 * min(0.0, slope) - 0.5 * residuals.std()
    return {
        "gini_stability": float(score),
        "gini_mean": float(ginis.mean()),
        "gini_slope": float(slope),
        "gini_resid_std": float(residuals.std()),
    }


def select_threshold(y_true, y_proba) -> tuple[float, float]:
    """Return ``(threshold, f1)`` for the cut that maximizes F1.

    Pass out-of-fold probabilities, never holdout ones — choosing the cut on the
    data it is evaluated on would overstate precision/recall.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # The curve has one more (precision, recall) point than thresholds; the
    # last point (recall=0) has no threshold, so drop it.
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])
