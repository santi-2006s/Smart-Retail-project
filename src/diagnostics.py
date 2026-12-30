"""Segmented error analysis helpers comparing observed vs recovered models."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics import compute_forecast_metrics


def compute_group_comparison(
    df: pd.DataFrame,
    group_col: str,
    baseline_col: str = "pred_observed",
    candidate_col: str = "pred_recovered",
    actual_col: str = "sale_amount",
) -> pd.DataFrame:
    """Compare baseline and candidate forecast metrics across segments."""
    rows = []
    for group_val, sub in df.groupby(group_col, observed=False, sort=True):
        if len(sub) == 0:
            continue
        actual = sub[actual_col].to_numpy(dtype=np.float64)
        base_m = compute_forecast_metrics(actual, sub[baseline_col].to_numpy(dtype=np.float64))
        cand_m = compute_forecast_metrics(actual, sub[candidate_col].to_numpy(dtype=np.float64))
        mae_change_pct = (
            100.0 * (cand_m["mae"] - base_m["mae"]) / base_m["mae"]
            if base_m["mae"] > 0
            else np.nan
        )
        rows.append({
            "segment_type": group_col,
            "segment": str(group_val),
            "rows": base_m["rows_scored"],
            "actual_sales_sum": base_m["actual_sales_sum"],
            "baseline_mae": base_m["mae"],
            "candidate_mae": cand_m["mae"],
            "mae_change_pct": mae_change_pct,
            "baseline_wape_pct": base_m["wape_pct"],
            "candidate_wape_pct": cand_m["wape_pct"],
            "wape_diff_pp": cand_m["wape_pct"] - base_m["wape_pct"],
            "baseline_bias_pct": base_m["bias_pct"],
            "candidate_bias_pct": cand_m["bias_pct"],
        })
    return pd.DataFrame(rows)
