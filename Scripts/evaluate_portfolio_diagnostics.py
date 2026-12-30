"""Run portfolio diagnostics: error analysis, business cost matrix, drift, and SVG visuals.

Reuses the exact feature pipeline, split, and LightGBM hyperparameters from
Scripts/evaluate_upgraded_modeling.py for Arm A (Observed) and Arm D (Recovered median, alpha=0.5).
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "Scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "Scripts"))

from evaluate_upgraded_modeling import (  # noqa: E402
    UPGRADED_FEATURES,
    UPGRADED_OBSERVED_FEATURES,
    UPGRADED_PARAMS,
    build_feature_frame,
    fit_and_score,
    load_daily_base,
    load_recovered_series,
    to_pandas_matrix,
)
from src.diagnostics import compute_group_comparison  # noqa: E402
from src.drift import compute_drift_report  # noqa: E402
from src.metrics import evaluate_cost_grid  # noqa: E402
from src.plotting import (  # noqa: E402
    save_alpha_tradeoff_svg,
    save_business_cost_svg,
    save_feature_importance_and_drift_svg,
    save_horizon_and_stockout_svg,
    save_model_comparison_svg,
)

DIAG_DIR = ROOT / "reports" / "diagnostics"
FIG_DIR = ROOT / "reports" / "figures"

DRIFT_NUMERIC_FEATURES = [
    "sale_amount",
    "stock_hour6_22_cnt",
    "discount",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "lag_1",
    "lag_7",
    "obs_roll_mean_7",
    "obs_roll_mean_28",
    "rec_roll_mean_7",
    "stock_roll_mean_28",
    "obs_zero_rate_14",
]


def main() -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading daily base and median recovered series...", flush=True)
    daily_df = load_daily_base()
    feature_df = build_feature_frame(load_recovered_series(daily_df, "median"))

    train_df = feature_df.filter(
        (pl.col("dt") >= date(2024, 4, 25)) & (pl.col("dt") < date(2024, 6, 26))
    )
    eval_df = feature_df.filter(
        (pl.col("dt") >= date(2024, 6, 26)) & (pl.col("dt") < date(2024, 7, 3))
    )
    assert train_df["dt"].max() < eval_df["dt"].min()

    # 1. Fit Arm A (Observed) and Arm D (Recovered median, alpha=0.5)
    print("Fitting Arm A (Observed) and Arm D (Recovered median, alpha=0.5)...", flush=True)
    _, model_a = fit_and_score(
        train_df,
        eval_df,
        UPGRADED_OBSERVED_FEATURES,
        0.0,
        {"split": "test_eval", "model_name": "lgbm_upgraded_observed"},
        UPGRADED_PARAMS,
    )
    _, model_d = fit_and_score(
        train_df,
        eval_df,
        UPGRADED_FEATURES,
        0.5,
        {"split": "test_eval", "model_name": "lgbm_upgraded_median_a0.5"},
        UPGRADED_PARAMS,
    )

    pred_a = np.clip(model_a.predict(to_pandas_matrix(eval_df, UPGRADED_OBSERVED_FEATURES)), 0.0, None)
    pred_d = np.clip(model_d.predict(to_pandas_matrix(eval_df, UPGRADED_FEATURES)), 0.0, None)

    eval_pdf = eval_df.select(
        "store_id",
        "product_id",
        "dt",
        "sale_amount",
        "stock_hour6_22_cnt",
        "first_category_id",
        "management_group_id",
        "obs_roll_mean_28",
        "stock_roll_mean_28",
    ).to_pandas()
    eval_pdf["pred_observed"] = pred_a
    eval_pdf["pred_recovered"] = pred_d
    eval_pdf["horizon_day"] = (pd.to_datetime(eval_pdf["dt"]) - pd.Timestamp("2024-06-26")).dt.days + 1

    # Segment bins for error analysis
    eval_pdf["stockout_history_tier"] = pd.cut(
        eval_pdf["stock_roll_mean_28"].fillna(0.0),
        bins=[-0.01, 0.0, 2.0, 6.0, 24.0],
        labels=["0h (None)", "0-2h/day", "2-6h/day", "6h+/day"],
    )
    eval_pdf["volume_tier"] = pd.cut(
        eval_pdf["obs_roll_mean_28"].fillna(0.0),
        bins=[-0.01, 0.5, 1.5, 3.0, 1e9],
        labels=["Low (<=0.5)", "Medium (0.5-1.5)", "High (1.5-3.0)", "Top (>3.0)"],
    )

    no_stockout_pdf = eval_pdf[eval_pdf["stock_hour6_22_cnt"] == 0].copy()

    # 2. Asymmetric Inventory Cost Matrix (Newsvendor)
    cost_ratios = ((1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (5.0, 1.0))
    cost_all = evaluate_cost_grid(
        eval_pdf["sale_amount"].to_numpy(),
        eval_pdf["pred_observed"].to_numpy(),
        eval_pdf["pred_recovered"].to_numpy(),
        cost_ratios=cost_ratios,
        group_name="all_days",
    )
    cost_no_stk = evaluate_cost_grid(
        no_stockout_pdf["sale_amount"].to_numpy(),
        no_stockout_pdf["pred_observed"].to_numpy(),
        no_stockout_pdf["pred_recovered"].to_numpy(),
        cost_ratios=cost_ratios,
        group_name="no_stockout",
    )
    cost_df = pd.concat([cost_all, cost_no_stk], ignore_index=True)
    cost_df.to_csv(DIAG_DIR / "business_cost_matrix.csv", index=False)

    # 3. Segmented Error Analysis (on no_stockout_pdf to avoid censored-target distortion)
    err_horizon = compute_group_comparison(no_stockout_pdf, "horizon_day")
    err_stockout = compute_group_comparison(no_stockout_pdf, "stockout_history_tier")
    err_volume = compute_group_comparison(no_stockout_pdf, "volume_tier")
    err_category = compute_group_comparison(no_stockout_pdf, "management_group_id")

    err_horizon.to_csv(DIAG_DIR / "error_by_horizon.csv", index=False)
    err_stockout.to_csv(DIAG_DIR / "error_by_stockout_tier.csv", index=False)
    err_volume.to_csv(DIAG_DIR / "error_by_volume_tier.csv", index=False)
    err_category.to_csv(DIAG_DIR / "error_by_category.csv", index=False)

    # 4. Data Drift Report (Train vs Eval)
    print("Computing Train vs Eval PSI & KS-test drift report...", flush=True)
    train_drift_pdf = train_df.select(DRIFT_NUMERIC_FEATURES).to_pandas()
    eval_drift_pdf = eval_df.select(DRIFT_NUMERIC_FEATURES).to_pandas()
    drift_df = compute_drift_report(train_drift_pdf, eval_drift_pdf, DRIFT_NUMERIC_FEATURES)
    drift_df.to_csv(DIAG_DIR / "drift_report.csv", index=False)

    # 5. Export SVG Visuals
    print("Generating SVG figures in reports/figures/...", flush=True)
    upgraded_metrics = pd.read_csv(ROOT / "reports" / "modeling" / "upgraded" / "metrics.csv")
    fi_df = pd.read_csv(ROOT / "reports" / "modeling" / "upgraded" / "feature_importance.csv")

    save_model_comparison_svg(upgraded_metrics, FIG_DIR / "model_comparison.svg")
    save_alpha_tradeoff_svg(upgraded_metrics, FIG_DIR / "alpha_tradeoff.svg")
    save_business_cost_svg(cost_df, FIG_DIR / "business_cost_savings.svg")
    save_horizon_and_stockout_svg(err_horizon, err_stockout, FIG_DIR / "error_diagnostics.svg")
    save_feature_importance_and_drift_svg(fi_df, drift_df, FIG_DIR / "feature_importance_and_drift.svg")

    summary = {
        "test_rows_all": int(len(eval_pdf)),
        "test_rows_no_stockout": int(len(no_stockout_pdf)),
        "cost_3to1_no_stockout_reduction_pct": float(
            cost_df.loc[
                (cost_df["group"] == "no_stockout") & (cost_df["cost_ratio_label"] == "3:1"),
                "cost_reduction_pct",
            ].iloc[0]
        ),
        "cost_3to1_all_days_reduction_pct": float(
            cost_df.loc[
                (cost_df["group"] == "all_days") & (cost_df["cost_ratio_label"] == "3:1"),
                "cost_reduction_pct",
            ].iloc[0]
        ),
        "major_drift_features": drift_df.loc[drift_df["psi_status"] == "major_shift", "feature"].tolist(),
        "moderate_drift_features": drift_df.loc[drift_df["psi_status"] == "moderate_shift", "feature"].tolist(),
    }
    (DIAG_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== BUSINESS COST MATRIX ===", flush=True)
    print(cost_df[["group", "cost_ratio_label", "cost_reduction_pct", "stockout_units_reduced", "baseline_fill_rate_pct", "candidate_fill_rate_pct"]].to_string(index=False))
    print("\n=== ERROR BY STOCKOUT HISTORY TIER (NO STOCKOUT) ===", flush=True)
    print(err_stockout[["segment", "rows", "baseline_mae", "candidate_mae", "mae_change_pct"]].to_string(index=False))
    print("\n=== DRIFT REPORT (TOP 8 BY PSI) ===", flush=True)
    print(drift_df[["feature", "train_mean", "eval_mean", "psi", "psi_status", "ks_stat"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
