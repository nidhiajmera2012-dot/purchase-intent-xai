import numpy as np

from src.models.threshold import best_threshold, profit_curve


def test_perfect_model_profit():
    y = np.array([1, 1, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.1, 0.2, 0.1])
    curve = profit_curve(y, proba, purchase_value=100, intervention_cost=10)
    best = best_threshold(curve)
    # 2 buyers caught, 2 flagged: 2 * 100 - 2 * 10 = 180
    assert best["profit"] == 180
    assert best["caught"] == 2
    assert best["flagged"] == 2


def test_expensive_intervention_raises_threshold():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    proba = np.clip(y * 0.3 + rng.random(2000) * 0.7, 0, 1)
    cheap = best_threshold(profit_curve(y, proba, 100, 5))["threshold"]
    costly = best_threshold(profit_curve(y, proba, 100, 60))["threshold"]
    assert costly > cheap


def test_lower_uplift_raises_threshold():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    proba = np.clip(y * 0.3 + rng.random(2000) * 0.7, 0, 1)
    full = best_threshold(profit_curve(y, proba, 100, 20, uplift=1.0))["threshold"]
    low = best_threshold(profit_curve(y, proba, 100, 20, uplift=0.3))["threshold"]
    assert low >= full
