from datetime import date, timedelta
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DAILY_KEYS = ["store_id", "product_id", "dt"]
PROFILE_KEYS = ["store_id", "product_id", "weekday", "hour"]


def read_data(freq):
    return pl.scan_parquet(PROCESSED_DIR / f"{freq}.parquet")


def recover_week(hourly, daily, week_start, week_end):
    in_target_week = (pl.col("dt") >= week_start) & (pl.col("dt") < week_end)

    history = hourly.filter(
        (pl.col("dt") < week_start) & ~pl.col("is_stockout")
    )
    profiles = history.group_by(PROFILE_KEYS).agg(
        pl.col("hourly_sales").median().alias("median_sales"),
    )

    stockout = (
        hourly.filter(in_target_week & pl.col("is_stockout"))
        .join(profiles, on=PROFILE_KEYS, how="left")
        .with_columns(
            (pl.col("median_sales") - pl.col("hourly_sales"))
            .clip(lower_bound=0)
            .alias("estimated_lost_sales")
        )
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
        recovered = recover_week(hourly, daily, week_start, week_end)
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
        print(summary.collect(engine="streaming"))

        
        # Save daily demand estimates for this week.
        output_path = PROCESSED_DIR / f"recovered_{week_start}.parquet"
        recovered.sink_parquet(output_path)


if __name__ == "__main__":
    main()
