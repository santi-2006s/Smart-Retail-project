from datetime import date
import numpy as np
import polars as pl
from Scripts.recover import fit_em_profiles, estimate_stockout_hours

def test_em_censored_mean():
    history = pl.DataFrame({
        "store_id": [1, 1, 1], "product_id": [1, 1, 1],
        "weekday": [1, 1, 1], "hour": [6, 6, 6],
        "hourly_sales": [1.0, 3.0, 4.0],
        "is_stockout": [False, False, True],
    }).lazy()
    result = fit_em_profiles(history).collect()
    # Exponential censored MLE = total observed sales / uncensored count.
    assert np.isclose(result["em_mean"][0], 4.0)
    target = history.tail(1)
    estimate = estimate_stockout_hours(history, target, methods=("em",)).collect()
    assert np.isclose(estimate["em"][0], 8.0)

def test_em_without_observed_history():
    history = pl.DataFrame({
        "store_id": [1], "product_id": [1], "weekday": [1], "hour": [6],
        "hourly_sales": [2.0], "is_stockout": [True],
    }).lazy()
    assert fit_em_profiles(history).collect().is_empty()
    result = estimate_stockout_hours(history, history, methods=("em",)).collect()
    assert result["em"][0] is None
