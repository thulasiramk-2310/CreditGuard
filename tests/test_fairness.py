"""Fairness audit math: four-fifths rule and recall gap."""
import numpy as np
import pandas as pd

from src.monitoring.fairness import age_band, audit


def test_equal_treatment_passes():
    rng = np.random.default_rng(0)
    n = 4000
    groups = pd.Series(rng.choice(["F", "M"], n))
    y = (rng.random(n) < 0.1).astype(int)
    proba = np.clip(0.05 + 0.3 * y + rng.normal(0, 0.05, n), 0, 1)
    r = audit(groups, y, proba, threshold=0.2)
    assert r["disparate_impact_pass"] and r["equal_opportunity_pass"]


def test_group_declined_far_more_fails_four_fifths():
    groups = pd.Series(["F"] * 100 + ["M"] * 100)
    y = np.array([0, 1] * 100)
    proba = np.r_[np.full(100, 0.9), np.full(100, 0.1)]  # every F declined
    r = audit(groups, y, proba, threshold=0.5)
    assert r["groups"]["F"]["approval_rate"] == 0.0
    assert not r["disparate_impact_pass"] and not r["equal_opportunity_pass"]


def test_age_band_from_days():
    bands = age_band(pd.Series([-20 * 365.25, -50 * 365.25, -70 * 365.25]))
    assert list(bands.astype(str)) == ["<25", "45-59", "60+"]
