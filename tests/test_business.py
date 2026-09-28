import numpy as np
import pytest

from src.models.business import business_kpis


def test_business_kpis_hand_computed():
    # 4 applicants: one caught default, one missed default, one wrongly
    # declined good customer, one approved good customer.
    y = [1, 1, 0, 0]
    proba = [0.9, 0.1, 0.8, 0.05]
    amount = [100.0, 200.0, 300.0, 400.0]
    k = business_kpis(y, proba, amount, threshold=0.5, lgd=0.5, margin=0.1)

    assert k["approval_rate"] == 0.5
    assert k["defaults_caught"] == 0.5
    assert k["good_customers_declined"] == 0.5
    assert k["accuracy"] == 0.5
    assert k["expected_loss_approve_all"] == pytest.approx(150.0)   # 0.5 * (100 + 200)
    assert k["expected_loss_model"] == pytest.approx(100.0)         # missed default only
    assert k["margin_forgone"] == pytest.approx(30.0)               # 0.1 * 300
    assert k["net_benefit"] == pytest.approx(20.0)                  # 50 avoided - 30 forgone


def test_business_kpis_missing_amount_uses_median():
    k = business_kpis([1, 0, 0], [0.9, 0.1, 0.1], [np.nan, 100.0, 300.0], threshold=0.5, lgd=1.0)
    assert k["loss_avoided"] == pytest.approx(200.0)
