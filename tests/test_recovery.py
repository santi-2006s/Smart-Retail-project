from datetime import date
import numpy as np
import polars as pl
from Scripts.recover import recover_week


def test_recover_week_preserves_keys_and_estimates_loss():
    hourly = pl.DataFrame({
        "store_id": [1, 1, 1, 1, 1, 1],
        "product_id": [10, 10, 10, 10, 10, 10],
        "dt": [
            date(2024, 4, 18), date(2024, 4, 18),
            date(2024, 4, 25), date(2024, 4, 25),
            date(2024, 4, 26), date(2024, 4, 26),
        ],
        "weekday": [4, 4, 4, 4, 5, 5],
        "hour": [8, 9, 8, 9, 8, 9],
        "hourly_sales": [3.0, 2.0, 1.0, 2.0, 4.0, 1.0],
        "is_stockout": [False, False, True, False, False, False],
    }).lazy()

    daily = pl.DataFrame({
        "store_id": [1, 1],
        "product_id": [10, 10],
        "dt": [date(2024, 4, 25), date(2024, 4, 26)],
        "sale_amount": [3.0, 5.0],
    }).lazy()

    result = (
        recover_week(hourly, daily, date(2024, 4, 25), date(2024, 5, 2), method="median")
        .collect()
        .sort("dt")
    )

    assert result.height == 2
    assert result["stockout_hours"].to_list() == [1, 0]
    assert result["unscored_stockout_hours"].to_list() == [0, 0]
    assert np.allclose(result["daily_estimated_lost_sales"].to_list(), [2.0, 0.0])
    assert np.allclose(result["estimated_daily_demand"].to_list(), [5.0, 5.0])
