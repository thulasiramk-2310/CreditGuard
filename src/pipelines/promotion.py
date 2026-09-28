"""Champion/challenger promotion rule (pure logic, no ML dependencies).

Kept apart from ``retrain`` so it can be imported and tested without MLflow,
LightGBM or the data.
"""
from __future__ import annotations

# A challenger below this AUC is never promoted, however it compares.
AUC_FLOOR = 0.70


def should_promote(champ: dict, chall: dict, min_gain: float, stability_tol: float) -> tuple[bool, str]:
    gain = chall["auc"] - champ["auc"]
    if chall["auc"] < AUC_FLOOR:
        return False, f"challenger AUC {chall['auc']:.4f} below floor {AUC_FLOOR}"
    if gain < min_gain:
        return False, f"AUC gain {gain:+.4f} below required {min_gain:+.4f}"
    if chall["gini_stability"] < champ["gini_stability"] - stability_tol:
        return False, (f"stability dropped {champ['gini_stability']:.4f} -> "
                       f"{chall['gini_stability']:.4f}")
    return True, f"AUC {champ['auc']:.4f} -> {chall['auc']:.4f} ({gain:+.4f})"
