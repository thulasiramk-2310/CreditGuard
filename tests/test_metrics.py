import numpy as np

from src.models.metrics import compute_metrics, gini_stability, select_threshold


def test_select_threshold_finds_separating_cut():
    """Perfectly separable scores: the chosen cut must give F1 = 1."""
    y = np.array([0, 0, 0, 0, 1, 1])
    proba = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.9])
    threshold, f1 = select_threshold(y, proba)
    assert f1 == 1.0
    assert compute_metrics(y, proba, threshold=threshold)["f1"] == 1.0


def test_select_threshold_beats_default_on_low_scores():
    """Imbalanced data where every score is < 0.5: the default cut predicts no
    positives (F1 = 0); the tuned cut must do better and stay in (0, 1)."""
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.08).astype(int)
    proba = np.clip(0.05 + 0.2 * y + rng.normal(0, 0.05, 2000), 0.001, 0.45)
    threshold, f1 = select_threshold(y, proba)
    assert 0.0 < threshold < 0.5
    assert f1 > compute_metrics(y, proba)["f1"]
    assert abs(compute_metrics(y, proba, threshold=threshold)["f1"] - f1) < 1e-9


def test_gini_stability_penalizes_decay():
    """Same average ranking power, but decaying over weeks -> lower score."""
    rng = np.random.default_rng(1)
    weeks = np.repeat(np.arange(10), 400)
    y = (rng.random(len(weeks)) < 0.2).astype(int)
    noise = rng.normal(0, 1, len(weeks))

    stable = y * 1.0 + noise
    decaying = y * (2.0 - 0.2 * weeks) + noise  # separation shrinks every week

    s = gini_stability(weeks, y, stable)
    d = gini_stability(weeks, y, decaying)
    assert d["gini_slope"] < 0
    assert d["gini_stability"] < s["gini_stability"]
    # a non-negative slope is never penalized
    assert s["gini_stability"] <= s["gini_mean"]
