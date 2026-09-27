import numpy as np

from src.models.metrics import compute_metrics, select_threshold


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
