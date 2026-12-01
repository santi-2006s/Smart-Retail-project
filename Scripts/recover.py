import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DAILY_KEYS = ["store_id", "product_id", "dt"]
PROFILE_KEYS = ["store_id", "product_id", "weekday", "hour"]
METHODS = ("median", "mean", "adjusted_mean", "em")


def read_data(freq):
    return pl.scan_parquet(PROCESSED_DIR / f"{freq}.parquet")


def fit_em_profiles(history):
    # Exponential demand with right censoring at observed stockout sales.
    stats = (
        history.group_by(PROFILE_KEYS)
        .agg(
            pl.len().alias("hours"),
            (~pl.col("is_stockout")).sum().alias("observed_hours"),
            pl.col("is_stockout").sum().alias("censored_hours"),
            pl.col("hourly_sales").sum().alias("sales_sum"),
        )
        .filter(pl.col("observed_hours") > 0)
        .collect(engine="streaming")
    )
    sales = stats["sales_sum"].to_numpy()
    hours = stats["hours"].to_numpy()
    censored = stats["censored_hours"].to_numpy()
    mean = sales / hours
    for _ in range(1000):
        # E-step: E[demand | demand >= sales] = sales + mean.
        # M-step: mean of observed and expected censored demand.
        updated = (sales + censored * mean) / hours
        if np.allclose(updated, mean, rtol=1e-8, atol=1e-10):
            mean = updated
            break
        mean = updated
    else:
        raise RuntimeError("EM did not converge within 1000 iterations.")
    return stats.select(PROFILE_KEYS).with_columns(pl.Series("em_mean", mean)).lazy()


def estimate_stockout_hours(history, target, methods=METHODS):
    profile_stats = []
    if "median" in methods:
        profile_stats.append(pl.col("hourly_sales").median().alias("median"))
    if "mean" in methods or "adjusted_mean" in methods:
        profile_stats.append(pl.col("hourly_sales").mean().alias("mean"))

    profiles = history.filter(~pl.col("is_stockout")).group_by(PROFILE_KEYS).agg(
        profile_stats
    )

    if "em" in methods:
        profiles = profiles.join(fit_em_profiles(history), on=PROFILE_KEYS, how="full", coalesce=True)

    stockout = target.filter(pl.col("is_stockout")).join(
        profiles, on=PROFILE_KEYS, how="left"
    )
    if "em" in methods:
        stockout = stockout.with_columns(
            (pl.col("em_mean") + pl.col("hourly_sales").fill_null(0)).alias("em")
        )
    if "adjusted_mean" not in methods:
        return stockout

    # Use in-stock sales before the first stockout to adjust the mean.
    first_stockout = target.filter(pl.col("is_stockout")).group_by(DAILY_KEYS).agg(
        pl.col("hour").min().alias("first_stockout")
    )
    scales = (
        target.join(first_stockout, on=DAILY_KEYS, how="inner")
        .filter(pl.col("hour") < pl.col("first_stockout"))
        .join(profiles.select(*PROFILE_KEYS, "mean"), on=PROFILE_KEYS, how="inner")
        .filter(pl.col("mean").is_not_null())
        .group_by(DAILY_KEYS)
        .agg(
            pl.len().alias("observed_hours"),
            pl.col("hourly_sales").sum().alias("observed_before"),
            pl.col("mean").sum().alias("expected_before"),
        )
        .select(
            *DAILY_KEYS,
            pl.when((pl.col("observed_hours") >= 2) & (pl.col("expected_before") >= 1))
            .then((pl.col("observed_before") / pl.col("expected_before")).clip(0.25, 4))
            .otherwise(1.0)
            .alias("scale"),
        )
    )
    return stockout.join(scales, on=DAILY_KEYS, how="left").with_columns(
        (pl.col("mean") * pl.col("scale").fill_null(1)).alias("adjusted_mean")
    )


def recover_week(hourly, daily, week_start, week_end, method="median"):
    if method not in METHODS:
        raise ValueError(f"Unknown recovery method: {method}. Choose from {METHODS}.")

    in_target_week = (pl.col("dt") >= week_start) & (pl.col("dt") < week_end)
    history = hourly.filter(pl.col("dt") < week_start)
    target = hourly.filter(in_target_week)

    stockout = estimate_stockout_hours(history, target, methods=(method,)).with_columns(
        (pl.col(method) - pl.col("hourly_sales"))
        .clip(lower_bound=0)
        .alias("estimated_lost_sales")
    )

    daily_losses = stockout.group_by(DAILY_KEYS).agg(
        pl.col("estimated_lost_sales").sum().alias("daily_estimated_lost_sales"),
        pl.len().alias("stockout_hours"),
        pl.col("estimated_lost_sales").null_count().alias("unscored_stockout_hours"),
    )

    # Keep every store-product-day, including days with no stockouts.
    return (
        daily.filter(in_target_week)
        .join(daily_losses, on=DAILY_KEYS, how="left")
        .with_columns(
            pl.col(
                "daily_estimated_lost_sales",
                "stockout_hours",
                "unscored_stockout_hours",
            ).fill_null(0)
        )
        .with_columns(
            (pl.col("sale_amount") + pl.col("daily_estimated_lost_sales"))
            .alias("estimated_daily_demand")
        )
    )


def main():
    parser = argparse.ArgumentParser(description="Recover weekly demand from stockout hours.")
    parser.add_argument("--method", choices=METHODS, default="median")
    method = parser.parse_args().method

    complete_train = (pl.col("split") == "train") & pl.col("is_complete_day")
    hourly = (
        read_data("hourly")
        .filter(complete_train & pl.col("hour").is_between(6, 21))
        .with_columns(pl.col("dt").dt.weekday().alias("weekday"))
    )
    daily = read_data("daily").filter(complete_train)


    # 2024-03-28 to 2024-06-25 All training_set
    # Reserve the first 4 weeks for historical profiles.
    recovery_start = date(2024, 4, 25)
    recovery_end = date(2024, 6, 19)  # Exclude validation.

    weeks = []
    week_start = recovery_start

    while week_start < recovery_end:
        week_end = min(
            week_start + timedelta(days=7),
            recovery_end,
    )
        
        weeks.append((week_start, week_end))
        week_start = week_end

    ## For recovery check
    # for start, end in weeks:
    #     print(f"{start} <= dt < {end}")


    for week_start, week_end in weeks:
        recovered = recover_week(
            hourly, daily, week_start, week_end, method=method
        ).collect(engine="streaming")
        summary = recovered.select(
            pl.col("dt").min().alias("first_date"),
            pl.col("dt").max().alias("last_date"),
            pl.len().alias("rows"),
            pl.struct(DAILY_KEYS).n_unique().alias("unique_keys"),
            (pl.col("stockout_hours") != pl.col("stock_hour6_22_cnt"))
            .sum()
            .alias("stockout_count_mismatches"),
            pl.col("unscored_stockout_hours").sum().alias("unscored_hours"),
            pl.col("daily_estimated_lost_sales").sum().alias("daily_total_loss"),
            pl.col("stockout_hours").sum().alias("total_stockout_hours"),

            (
                pl.col("unscored_stockout_hours").sum()
                / pl.col("stockout_hours").sum()
                * 100
            ).alias("unscored_pct"),
                    )
        print(summary)

        
        # Save daily demand estimates for this week.
        output_path = PROCESSED_DIR / method / f"recovered_{week_start}.parquet"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        recovered.write_parquet(output_path)


if __name__ == "__main__":
    main()
