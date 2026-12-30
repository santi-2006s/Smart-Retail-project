import numpy as np
import pandas as pd

from src.diagnostics import compute_group_comparison
from src.drift import classify_psi, compute_drift_report, compute_psi
from src.metrics import (
    compute_asymmetric_inventory_cost,
    compute_forecast_metrics,
    evaluate_cost_grid,
)


def test_forecast_and_asymmetric_cost_metrics():
    actual = np.array([10.0, 5.0, 0.0, 8.0])
    pred_base = np.array([8.0, 5.0, 1.0, 6.0])  # under by 4, over by 1
    pred_cand = np.array([10.0, 5.0, 1.0, 8.0])  # under by 0, over by 1

    m = compute_forecast_metrics(actual, pred_base)
    assert m["rows_scored"] == 4
    assert np.isclose(m["mae"], 1.25)
    assert np.isclose(m["underforecast_units"], 4.0)
    assert np.isclose(m["overforecast_units"], 1.0)

    c_base = compute_asymmetric_inventory_cost(actual, pred_base, stockout_cost=3.0, overstock_cost=1.0)
    c_cand = compute_asymmetric_inventory_cost(actual, pred_cand, stockout_cost=3.0, overstock_cost=1.0)
    assert np.isclose(c_base["total_cost"], 13.0)
    assert np.isclose(c_cand["total_cost"], 1.0)

    grid = evaluate_cost_grid(actual, pred_base, pred_cand, cost_ratios=((3.0, 1.0),))
    assert len(grid) == 1
    assert np.isclose(grid.loc[0, "cost_saved"], 12.0)
    assert np.isclose(grid.loc[0, "cost_reduction_pct"], 100.0 * 12.0 / 13.0)


def test_psi_and_drift_report():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=5000)
    same = rng.normal(loc=0.0, scale=1.0, size=5000)
    shifted = rng.normal(loc=1.5, scale=1.0, size=5000)

    psi_same = compute_psi(ref, same)
    psi_shifted = compute_psi(ref, shifted)
    assert psi_same < 0.05
    assert classify_psi(psi_same) == "stable"
    assert psi_shifted > 0.25
    assert classify_psi(psi_shifted) == "major_shift"

    train_df = pd.DataFrame({"x_stable": ref, "x_shifted": ref})
    eval_df = pd.DataFrame({"x_stable": same, "x_shifted": shifted})
    report = compute_drift_report(train_df, eval_df, ["x_stable", "x_shifted"])
    assert report.loc[0, "feature"] == "x_shifted"
    assert report.loc[0, "psi_status"] == "major_shift"


def test_group_comparison():
    df = pd.DataFrame({
        "horizon": [1, 1, 2, 2],
        "sale_amount": [10.0, 10.0, 5.0, 5.0],
        "pred_observed": [8.0, 8.0, 4.0, 4.0],
        "pred_recovered": [9.0, 9.0, 5.0, 5.0],
    })
    out = compute_group_comparison(df, "horizon")
    assert len(out) == 2
    assert (out["mae_change_pct"] < 0).all()
