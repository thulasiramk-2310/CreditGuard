"""Champion/challenger promotion rule."""
from src.pipelines.promotion import AUC_FLOOR, should_promote


def m(auc, stab):
    return {"auc": auc, "gini_stability": stab}


def test_promotes_on_clear_gain():
    ok, reason = should_promote(m(0.80, 0.60), m(0.81, 0.61), min_gain=0.002, stability_tol=0.01)
    assert ok and "+0.0100" in reason


def test_keeps_champion_on_small_gain():
    ok, _ = should_promote(m(0.80, 0.60), m(0.801, 0.60), min_gain=0.002, stability_tol=0.01)
    assert not ok


def test_keeps_champion_when_stability_drops():
    ok, reason = should_promote(m(0.80, 0.60), m(0.82, 0.55), min_gain=0.002, stability_tol=0.01)
    assert not ok and "stability" in reason


def test_floor_blocks_weak_challenger_even_if_better():
    ok, reason = should_promote(m(0.60, 0.20), m(AUC_FLOOR - 0.01, 0.30),
                                min_gain=0.002, stability_tol=0.01)
    assert not ok and "floor" in reason
