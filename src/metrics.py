"""Forecasting accuracy and asymmetric inventory cost metrics."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def compute_forecast_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Compute standard retail demand forecasting metrics."""
    y = np.asarray(actual, dtype=np.float64)
    yhat = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(yhat)
    y = y[mask]
    yhat = yhat[mask]
    if len(y) == 0:
        raise ValueError("No finite observations available to score.")

    err = yhat - y
    abs_err_sum = float(np.abs(err).sum())
    actual_sum = float(y.sum())
    pred_sum = float(yhat.sum())
    under_units = float(np.maximum(y - yhat, 0.0).sum())
    over_units = float(np.maximum(yhat - y, 0.0).sum())

    return {
        "rows_scored": int(len(y)),
        "actual_sales_sum": actual_sum,
        "pred_sales_sum": pred_sum,
        "mae": abs_err_sum / len(y),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "wape_pct": 100.0 * abs_err_sum / actual_sum if actual_sum > 0 else np.nan,
        "bias_pct": 100.0 * float(err.sum()) / actual_sum if actual_sum > 0 else np.nan,
        "underforecast_units": under_units,
        "overforecast_units": over_units,
    }


def compute_asymmetric_inventory_cost(
    actual: np.ndarray,
    pred: np.ndarray,
    stockout_cost: float = 3.0,
    overstock_cost: float = 1.0,
) -> dict[str, float]:
    """Compute Newsvendor-style asymmetric replenishment cost.

    Under-forecasting (actual > pred) incurs lost margin / stockout penalty.
    Over-forecasting (pred > actual) incurs holding / spoilage penalty.
    """
    if stockout_cost < 0 or overstock_cost < 0:
        raise ValueError("Cost weights must be non-negative.")

    y = np.asarray(actual, dtype=np.float64)
    yhat = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(yhat)
    y = y[mask]
    yhat = yhat[mask]
    if len(y) == 0:
        raise ValueError("No finite observations available to score.")

    stockout_units = np.maximum(y - yhat, 0.0)
    overstock_units = np.maximum(yhat - y, 0.0)
    stockout_total = float((stockout_cost * stockout_units).sum())
    overstock_total = float((overstock_cost * overstock_units).sum())
    total_cost = stockout_total + overstock_total

    return {
        "rows_scored": int(len(y)),
        "stockout_cost_weight": float(stockout_cost),
        "overstock_cost_weight": float(overstock_cost),
        "stockout_units": float(stockout_units.sum()),
        "overstock_units": float(overstock_units.sum()),
        "stockout_cost_total": stockout_total,
        "overstock_cost_total": overstock_total,
        "total_cost": total_cost,
        "avg_cost_per_row": total_cost / len(y),
        "in_stock_fill_rate_pct": 100.0 * (1.0 - float(stockout_units.sum()) / float(y.sum()))
        if float(y.sum()) > 0
        else np.nan,
    }


def evaluate_cost_grid(
    actual: np.ndarray,
    pred_baseline: np.ndarray,
    pred_candidate: np.ndarray,
    cost_ratios: Iterable[tuple[float, float]] = (
        (1.0, 1.0),
        (2.0, 1.0),
        (3.0, 1.0),
        (5.0, 1.0),
    ),
    group_name: str = "all_days",
) -> pd.DataFrame:
    """Compare baseline vs candidate forecasts across asymmetric cost ratios."""
    records = []
    for stockout_w, overstock_w in cost_ratios:
        base = compute_asymmetric_inventory_cost(actual, pred_baseline, stockout_w, overstock_w)
        cand = compute_asymmetric_inventory_cost(actual, pred_candidate, stockout_w, overstock_w)
        cost_saved = base["total_cost"] - cand["total_cost"]
        cost_reduction_pct = (
            100.0 * cost_saved / base["total_cost"] if base["total_cost"] > 0 else np.nan
        )
        records.append({
            "group": group_name,
            "stockout_cost_weight": stockout_w,
            "overstock_cost_weight": overstock_w,
            "cost_ratio_label": f"{stockout_w:g}:{overstock_w:g}",
            "rows_scored": base["rows_scored"],
            "baseline_total_cost": base["total_cost"],
            "candidate_total_cost": cand["total_cost"],
            "cost_saved": cost_saved,
            "cost_reduction_pct": cost_reduction_pct,
            "baseline_stockout_units": base["stockout_units"],
            "candidate_stockout_units": cand["stockout_units"],
            "stockout_units_reduced": base["stockout_units"] - cand["stockout_units"],
            "baseline_overstock_units": base["overstock_units"],
            "candidate_overstock_units": cand["overstock_units"],
            "baseline_fill_rate_pct": base["in_stock_fill_rate_pct"],
            "candidate_fill_rate_pct": cand["in_stock_fill_rate_pct"],
        })
    return pd.DataFrame(records)
