"""Evaluate upgraded LightGBM features and recovery targets on full 50,000 pairs."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import time

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
import polars as pl

from recover import DAILY_KEYS, METHODS, PROCESSED_DIR, read_data, recover_week

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "modeling" / "upgraded"
ABLATION_REPORT_DIR = REPORT_DIR.with_name("target_ablation")
TRAIN_WEEK_STARTS = [
    *[date(2024, 4, 25) + timedelta(days=7 * i) for i in range(8)],
    date(2024, 6, 19),
]  # 2024-04-25..2024-06-18 (from recover.py) + 2024-06-19..2024-06-25 (from evaluate_seasonal_test.py)

BASIC_FEATURES = ["lag_1", "lag_7", "lag_14", "weekday"]

CONTEXT_FEATURES = [
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "weekday",
    "day_of_month",
    "city_id",
    "store_id",
    "product_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
]

CATEGORICAL_FEATURES = [
    "weekday",
    "city_id",
    "store_id",
    "product_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
]

OBSERVED_HISTORY_FEATURES = [
    "lag_1",
    "lag_2",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "stock_lag_1",
    "stock_lag_7",
    "stock_lag_14",
    "obs_roll_mean_7",
    "obs_roll_mean_14",
    "obs_roll_mean_28",
    "obs_roll_std_7",
    "obs_roll_std_28",
    "obs_zero_rate_14",
    "stock_roll_mean_7",
    "stock_roll_mean_28",
    "instock_roll_mean_28",
    "same_weekday_obs_mean_4w",
]

RECOVERED_HISTORY_FEATURES = [
    "rec_lag_1",
    "rec_lag_7",
    "rec_lag_14",
    "rec_roll_mean_7",
    "rec_roll_mean_28",
    "same_weekday_rec_mean_4w",
]

UPGRADED_OBSERVED_FEATURES = CONTEXT_FEATURES + OBSERVED_HISTORY_FEATURES
UPGRADED_FEATURES = UPGRADED_OBSERVED_FEATURES + RECOVERED_HISTORY_FEATURES

UPGRADED_PARAMS = dict(
    objective="regression_l1",
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    cat_smooth=10.0,
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)

EVALUATION_WEEKS = (
    ("val_2024-06-19", date(2024, 6, 19), date(2024, 6, 26)),
    ("test_eval", date(2024, 6, 26), date(2024, 7, 3)),
)

TARGET_ABLATION_RUNS = (
    ("A", "lgbm_upgraded_observed", False, 0.0),
    ("B", "lgbm_upgraded_observed_history_median_a0.5", False, 0.5),
    ("C", "lgbm_upgraded_median_history_observed_target", True, 0.0),
    ("D", "lgbm_upgraded_median_a0.5", True, 0.5),
)


def load_daily_base():
    """Load complete daily records sorted by pair and date."""
    return (
        read_data("daily")
        .filter(pl.col("is_complete_day"))
        .select(
            *DAILY_KEYS,
            "split",
            "sale_amount",
            "stock_hour6_22_cnt",
            "discount",
            "holiday_flag",
            "activity_flag",
            "precpt",
            "avg_temperature",
            "avg_humidity",
            "avg_wind_level",
            "city_id",
            "management_group_id",
            "first_category_id",
            "second_category_id",
            "third_category_id",
        )
        .sort(DAILY_KEYS)
        .collect(engine="streaming")
    )


def load_recovered_series(daily_df, method):
    """Load precomputed train recovery weeks and causally recover the eval week."""
    train_frames = [
        pl.read_parquet(
            PROCESSED_DIR / method / f"recovered_{start:%Y-%m-%d}.parquet",
            columns=[*DAILY_KEYS, "estimated_daily_demand"],
        )
        for start in TRAIN_WEEK_STARTS
    ]
    complete_all = pl.col("is_complete_day")
    hourly_all = (
        read_data("hourly")
        .filter(complete_all & pl.col("hour").is_between(6, 21))
        .with_columns(pl.col("dt").dt.weekday().alias("weekday"))
    )
    daily_all = read_data("daily").filter(complete_all)
    eval_recovered = (
        recover_week(hourly_all, daily_all, date(2024, 6, 26), date(2024, 7, 3), method=method)
        .select(*DAILY_KEYS, "estimated_daily_demand")
        .collect(engine="streaming")
    )
    combined = pl.concat([*train_frames, eval_recovered]).sort(DAILY_KEYS)
    assert combined.height == combined.select(pl.struct(DAILY_KEYS).n_unique()).item()
    return daily_df.join(combined, on=DAILY_KEYS, how="left")


def build_feature_frame(df):
    """Build strictly causal lag and rolling features per store-product pair."""
    pair = ["store_id", "product_id"]
    df = df.sort(DAILY_KEYS).with_columns(
        pl.col("dt").dt.weekday().cast(pl.Int32).alias("weekday"),
        pl.col("dt").dt.day().cast(pl.Int32).alias("day_of_month"),
        pl.when(pl.col("stock_hour6_22_cnt") == 0)
        .then(pl.col("sale_amount"))
        .otherwise(None)
        .alias("_instock_sale"),
        (pl.col("sale_amount") == 0).cast(pl.Float32).alias("_is_zero"),
        pl.col("estimated_daily_demand").fill_null(pl.col("sale_amount")).alias("_rec_filled"),
    )

    df = df.with_columns(
        *[pl.col("sale_amount").shift(k).over(pair).alias(f"lag_{k}") for k in (1, 2, 7, 14, 21, 28)],
        *[pl.col("stock_hour6_22_cnt").shift(k).over(pair).alias(f"stock_lag_{k}") for k in (1, 7, 14)],
        *[pl.col("_rec_filled").shift(k).over(pair).alias(f"rec_lag_{k}") for k in (1, 7, 14, 21, 28)],
        pl.col("sale_amount").shift(1).over(pair).alias("_obs_s1"),
        pl.col("stock_hour6_22_cnt").cast(pl.Float32).shift(1).over(pair).alias("_stk_s1"),
        pl.col("_is_zero").shift(1).over(pair).alias("_zero_s1"),
        pl.col("_instock_sale").shift(1).over(pair).alias("_instock_s1"),
        pl.col("_rec_filled").shift(1).over(pair).alias("_rec_s1"),
    )

    df = df.with_columns(
        pl.col("_obs_s1").rolling_mean(window_size=7, min_samples=1).over(pair).alias("obs_roll_mean_7"),
        pl.col("_obs_s1").rolling_mean(window_size=14, min_samples=1).over(pair).alias("obs_roll_mean_14"),
        pl.col("_obs_s1").rolling_mean(window_size=28, min_samples=1).over(pair).alias("obs_roll_mean_28"),
        pl.col("_obs_s1").rolling_std(window_size=7, min_samples=2).over(pair).alias("obs_roll_std_7"),
        pl.col("_obs_s1").rolling_std(window_size=28, min_samples=2).over(pair).alias("obs_roll_std_28"),
        pl.col("_zero_s1").rolling_mean(window_size=14, min_samples=1).over(pair).alias("obs_zero_rate_14"),
        pl.col("_stk_s1").rolling_mean(window_size=7, min_samples=1).over(pair).alias("stock_roll_mean_7"),
        pl.col("_stk_s1").rolling_mean(window_size=28, min_samples=1).over(pair).alias("stock_roll_mean_28"),
        pl.col("_instock_s1").rolling_mean(window_size=28, min_samples=1).over(pair).alias("instock_roll_mean_28"),
        pl.col("_rec_s1").rolling_mean(window_size=7, min_samples=1).over(pair).alias("rec_roll_mean_7"),
        pl.col("_rec_s1").rolling_mean(window_size=28, min_samples=1).over(pair).alias("rec_roll_mean_28"),
        pl.mean_horizontal("lag_7", "lag_14", "lag_21", "lag_28").alias("same_weekday_obs_mean_4w"),
        pl.mean_horizontal("rec_lag_7", "rec_lag_14", "rec_lag_21", "rec_lag_28").alias("same_weekday_rec_mean_4w"),
    )
    return df.drop([col for col in df.columns if col.startswith("_")])


def to_pandas_matrix(df, features):
    """Convert selected Polars columns to memory-compact pandas DataFrame for LightGBM."""
    pdf = df.select(features).to_pandas()
    for col in features:
        if col in CATEGORICAL_FEATURES:
            pdf[col] = pdf[col].astype("category")
        else:
            pdf[col] = pdf[col].astype(np.float32)
    return pdf


def score_predictions(eval_df, preds, metadata):
    """Score predictions on all_days and no_stockout using MAE, WAPE, and bias."""
    scored_base = eval_df.select("sale_amount", "stock_hour6_22_cnt").with_columns(
        pl.Series("prediction", preds)
    )
    rows = []
    for group_name, subset in (
        ("all_days", scored_base),
        ("no_stockout", scored_base.filter(pl.col("stock_hour6_22_cnt") == 0)),
    ):
        valid = subset.filter(pl.col("prediction").is_not_null())
        err = valid["prediction"] - valid["sale_amount"]
        abs_err_sum = err.abs().sum()
        actual_sum = valid["sale_amount"].sum()
        rows.append({
            **metadata,
            "group": group_name,
            "rows_scored": valid.height,
            "coverage_pct": 100.0 * valid.height / subset.height,
            "actual_sales_sum": actual_sum,
            "mae": abs_err_sum / valid.height,
            "wape_pct": 100.0 * abs_err_sum / actual_sum if actual_sum > 0 else np.nan,
            "bias_pct": 100.0 * err.sum() / actual_sum if actual_sum > 0 else np.nan,
        })
    return rows


def fit_and_score(train_df, eval_df, features, alpha, metadata, params):
    """Fit LGBMRegressor on blended target and return scored metrics plus model."""
    assert train_df["estimated_daily_demand"].null_count() == 0
    train_target = (
        train_df["sale_amount"]
        + alpha * (train_df["estimated_daily_demand"] - train_df["sale_amount"])
    ).to_numpy().astype(np.float32)
    X_train = to_pandas_matrix(train_df, features)
    X_eval = to_pandas_matrix(eval_df, features)

    t0 = time.time()
    model = LGBMRegressor(**params)
    model.fit(X_train, train_target)
    preds = np.clip(model.predict(X_eval), 0.0, None)
    elapsed = time.time() - t0
    records = score_predictions(eval_df, preds, {**metadata, "fit_seconds": round(elapsed, 2)})
    print(
        f"[{metadata['split']} | {metadata['model_name']}] ({elapsed:.1f}s) "
        + " | ".join(
            f"{r['group']}: MAE={r['mae']:.6f}, WAPE={r['wape_pct']:.2f}%"
            for r in records
        ),
        flush=True,
    )
    return records, model


def run_split_experiments(
    feature_df, split_name, train_end_exclusive, eval_start, eval_end_exclusive,
    method_label, configs, *, target_ablation=False,
):
    """Run all configured models for one train/eval window."""
    train_df = feature_df.filter(
        (pl.col("dt") >= date(2024, 4, 25)) & (pl.col("dt") < train_end_exclusive)
    )
    eval_df = feature_df.filter(
        (pl.col("dt") >= eval_start) & (pl.col("dt") < eval_end_exclusive)
    )
    assert train_df["dt"].max() < eval_df["dt"].min()

    if target_ablation:
        for frame in (train_df, eval_df):
            assert frame.select(pl.struct("store_id", "product_id").n_unique()).item() == 50_000
            assert frame.select(pl.struct(DAILY_KEYS).n_unique()).item() == frame.height
        assert eval_df.height == 350_000
        expected_no_stockout = {"val_2024-06-19": 198_987, "test_eval": 206_562}
        assert eval_df.filter(pl.col("stock_hour6_22_cnt") == 0).height == expected_no_stockout[split_name]
        print(f"[{split_name}] training rows: {train_df.height:,}; evaluation rows: {eval_df.height:,}", flush=True)

    results = []
    importances = []

    if configs.get("include_baselines", False):
        naive_preds = eval_df["lag_7"].to_numpy()
        results.extend(score_predictions(eval_df, naive_preds, {
            "split": split_name, "model_name": "seasonal_naive",
            "feature_tier": "lag_7", "recovery_method": "none", "alpha": 0.0, "fit_seconds": 0.0,
        }))

        basic_params = dict(
            objective="regression_l1", n_estimators=100, random_state=42, n_jobs=-1, verbosity=-1,
        )
        rec, _ = fit_and_score(
            train_df, eval_df, BASIC_FEATURES, 0.0,
            {"split": split_name, "model_name": "lgbm_basic_observed",
             "feature_tier": "basic", "recovery_method": "none", "alpha": 0.0},
            basic_params,
        )
        results.extend(rec)

        rec, _ = fit_and_score(
            train_df, eval_df, BASIC_FEATURES, 0.5,
            {"split": split_name, "model_name": f"lgbm_basic_{method_label}_a0.5",
             "feature_tier": "basic", "recovery_method": method_label, "alpha": 0.5},
            basic_params,
        )
        results.extend(rec)

    runs = TARGET_ABLATION_RUNS if target_ablation else [
        (
            None,
            f"lgbm_upgraded_{method_label}_a{alpha:g}" if alpha else "lgbm_upgraded_observed",
            bool(alpha),
            alpha,
        )
        for alpha in configs["alphas"]
    ]
    for arm, name, use_recovered_history, alpha in runs:
        feats = UPGRADED_FEATURES if use_recovered_history else UPGRADED_OBSERVED_FEATURES
        metadata = {
            "split": split_name, "model_name": name, "feature_tier": "upgraded",
            "recovery_method": method_label if use_recovered_history or alpha else "none",
            "alpha": alpha,
        }
        if target_ablation:
            metadata.update(arm=arm, recovered_history=use_recovered_history, rows_trained=train_df.height)
        rec, model = fit_and_score(
            train_df, eval_df, feats, alpha, metadata, UPGRADED_PARAMS,
        )
        results.extend(rec)
        if not target_ablation and split_name == "test_eval" and method_label == "median" and alpha in (0.0, 0.5):
            imp = pd.DataFrame({
                "split": split_name,
                "model_name": name,
                "feature": feats,
                "gain_importance": model.booster_.feature_importance(importance_type="gain"),
                "split_importance": model.booster_.feature_importance(importance_type="split"),
            }).sort_values("gain_importance", ascending=False)
            importances.append(imp)

    return results, importances


def add_relative_comparisons(df):
    """Add %MAE change and WAPE pp difference vs benchmarks within each split & group."""
    benchmarks = [
        ("seasonal_naive", "vs_seasonal"),
        ("lgbm_basic_observed", "vs_basic_lgbm"),
        ("lgbm_upgraded_observed", "vs_upgraded_obs"),
    ]
    out = df.copy()
    for model_name, prefix in benchmarks:
        ref = (
            out.loc[out["model_name"].eq(model_name), ["split", "group", "mae", "wape_pct"]]
            .rename(columns={"mae": f"_{prefix}_mae", "wape_pct": f"_{prefix}_wape"})
        )
        out = out.merge(ref, on=["split", "group"], how="left", validate="many_to_one")
        out[f"{prefix}_mae_change_pct"] = 100.0 * (out["mae"] - out[f"_{prefix}_mae"]) / out[f"_{prefix}_mae"]
        out[f"{prefix}_wape_diff_pp"] = out["wape_pct"] - out[f"_{prefix}_wape"]
        out = out.drop(columns=[f"_{prefix}_mae", f"_{prefix}_wape"])
    return out


def run_target_ablation():
    """Compare training targets with and without recovered-history features."""
    feature_df = build_feature_frame(load_recovered_series(load_daily_base(), "median"))
    records = []
    for split_name, eval_start, eval_end in EVALUATION_WEEKS:
        split_records, _ = run_split_experiments(
            feature_df, split_name, eval_start, eval_start, eval_end, "median", {},
            target_ablation=True,
        )
        records.extend(split_records)

    write_target_ablation_reports(pd.DataFrame(records))


def write_target_ablation_reports(metrics):
    """Save paired target comparisons and verify the legacy controls."""
    assert len(metrics) == 16 and metrics["coverage_pct"].eq(100.0).all()
    assert np.isfinite(metrics[["mae", "wape_pct"]].to_numpy()).all()

    comparisons = []
    for (split, group), runs in metrics.groupby(["split", "group"], sort=False):
        scores = runs.set_index("arm")
        for before, after in (("A", "B"), ("C", "D")):
            comparisons.append({
                "split": split, "group": group, "from_arm": before, "to_arm": after,
                "mae_before": scores.at[before, "mae"], "mae_after": scores.at[after, "mae"],
                "mae_change_pct": 100.0 * (scores.at[after, "mae"] / scores.at[before, "mae"] - 1),
                "wape_diff_pp": scores.at[after, "wape_pct"] - scores.at[before, "wape_pct"],
            })

    match_keys = ["split", "group", "model_name"]
    match_columns = ["rows_scored", "coverage_pct", "actual_sales_sum", "mae", "wape_pct", "bias_pct"]
    prior = pd.read_csv(REPORT_DIR / "metrics.csv")
    reproduced = metrics.loc[metrics["arm"].isin(["A", "D"]), ["arm", *match_keys, *match_columns]]
    reproduced = reproduced.merge(
        prior[match_keys + match_columns], on=match_keys, how="left",
        suffixes=("", "_prior"), validate="one_to_one",
    )
    for column in match_columns:
        reproduced[f"{column}_delta"] = reproduced[column] - reproduced[f"{column}_prior"]
    reproduced["matches_exactly"] = reproduced[[f"{col}_delta" for col in match_columns]].eq(0).all(axis=1)
    reported_digits = {"mae": 6, "wape_pct": 2}
    reproduced["matches_at_reported_precision"] = (
        reproduced["rows_scored_delta"].eq(0)
        & reproduced["coverage_pct_delta"].eq(0)
        & reproduced["actual_sales_sum_delta"].abs().le(1e-9)
    )
    for column, digits in reported_digits.items():
        reproduced["matches_at_reported_precision"] &= (
            reproduced[column].round(digits).eq(reproduced[f"{column}_prior"].round(digits))
        )

    ABLATION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(ABLATION_REPORT_DIR / "metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(ABLATION_REPORT_DIR / "target_comparisons.csv", index=False)
    reproduced.to_csv(ABLATION_REPORT_DIR / "reproduction_check.csv", index=False)
    config = {
        "pairs": 50_000,
        "recovery_method": "median",
        "observed_features": UPGRADED_OBSERVED_FEATURES,
        "recovered_history_features": RECOVERED_HISTORY_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "lightgbm_params": UPGRADED_PARAMS,
        "arms": {
            arm: {"alpha": alpha, "recovered_history": history, "model_name": name}
            for arm, name, history, alpha in TARGET_ABLATION_RUNS
        },
        "train_start": "2024-04-25",
        "splits": {
            name: {"train_end_exclusive": str(start), "eval_start": str(start), "eval_end_exclusive": str(end)}
            for name, start, end in EVALUATION_WEEKS
        },
        "scoring_target": "sale_amount",
        "no_stockout_filter": "stock_hour6_22_cnt == 0",
        "reference_metrics": "reports/modeling/upgraded/metrics.csv",
        "reproduction_reported_digits": reported_digits,
    }
    (ABLATION_REPORT_DIR / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved target ablation results to {ABLATION_REPORT_DIR}", flush=True)
    if not reproduced["matches_at_reported_precision"].all():
        raise RuntimeError("A or D differs from the prior report at its displayed precision. See reproduction_check.csv.")
    if not reproduced["matches_exactly"].all():
        print("A and D agree at the displayed precision. Exact differences are in reproduction_check.csv.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-ablation", action="store_true", help="Run the four median target ablation arms.")
    if parser.parse_args().target_ablation:
        run_target_ablation()
        return

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    daily_df = load_daily_base()

    all_records = []
    all_importances = []

    # 1. Median: run validation week (2024-06-19..25) and official eval week (2024-06-26..07-02)
    median_features = build_feature_frame(load_recovered_series(daily_df, "median"))
    val_recs, _ = run_split_experiments(
        median_features,
        "val_2024-06-19",
        date(2024, 6, 19),
        date(2024, 6, 19),
        date(2024, 6, 26),
        "median",
        {"include_baselines": True, "alphas": (0.0, 0.25, 0.5, 1.0)},
    )
    all_records.extend(val_recs)

    test_recs, imps = run_split_experiments(
        median_features,
        "test_eval",
        date(2024, 6, 26),
        date(2024, 6, 26),
        date(2024, 7, 3),
        "median",
        {"include_baselines": True, "alphas": (0.0, 0.25, 0.5, 1.0)},
    )
    all_records.extend(test_recs)
    all_importances.extend(imps)

    # 2. Other recovery methods (mean, adjusted_mean, em) at alpha=0.5 on both splits
    for method in ("mean", "adjusted_mean", "em"):
        feat_df = build_feature_frame(load_recovered_series(daily_df, method))
        for split_name, train_end, ev_start, ev_end in (
            ("val_2024-06-19", date(2024, 6, 19), date(2024, 6, 19), date(2024, 6, 26)),
            ("test_eval", date(2024, 6, 26), date(2024, 6, 26), date(2024, 7, 3)),
        ):
            recs, _ = run_split_experiments(
                feat_df, split_name, train_end, ev_start, ev_end, method,
                {"include_baselines": False, "alphas": (0.5,)},
            )
            all_records.extend(recs)

    summary = add_relative_comparisons(pd.DataFrame(all_records))
    summary.to_csv(REPORT_DIR / "metrics.csv", index=False)
    print("\n=== SUMMARY ===", flush=True)
    print(
        summary[[
            "split", "model_name", "group", "mae", "wape_pct", "bias_pct",
            "vs_seasonal_mae_change_pct", "vs_basic_lgbm_mae_change_pct", "vs_upgraded_obs_mae_change_pct",
        ]].to_string(index=False),
        flush=True,
    )
    if all_importances:
        pd.concat(all_importances, ignore_index=True).to_csv(
            REPORT_DIR / "feature_importance.csv", index=False
        )

    config = {
        "pairs": 50000,
        "basic_features": BASIC_FEATURES,
        "upgraded_features": UPGRADED_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "splits": {
            "val_2024-06-19": {"train": "2024-04-25..2024-06-18", "eval": "2024-06-19..2024-06-25"},
            "test_eval": {"train": "2024-04-25..2024-06-25", "eval": "2024-06-26..2024-07-02"},
        },
        "methods_tested": list(METHODS),
    }
    (REPORT_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\nSaved results to:", REPORT_DIR)


if __name__ == "__main__":
    main()
