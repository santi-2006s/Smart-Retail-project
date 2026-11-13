from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "data"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
KEYS = ["store_id", "product_id", "dt"]
HOURLY_LISTS = ["hours_sale", "hours_stock_status"]
HOURS_PER_DAY = 24
OPEN_HOUR = 6
OPEN_HOURS = 16


def read_split(split):
    return pl.scan_parquet(RAW_DIR / f"{split}.parquet").with_columns(
        pl.col("dt").str.to_date("%Y-%m-%d"),
        pl.lit(split).alias("split"),
    )


def main():
    source = pl.concat([read_split("train"), read_split("eval")])
    hourly_sales = pl.col("hours_sale")
    hourly_status = pl.col("hours_stock_status")
    open_status = hourly_status.list.slice(OPEN_HOUR, OPEN_HOURS)

    # Check the paired lists before exploding them into rows.
    days = source.with_columns(
        pl.all_horizontal(
            pl.col(column).list.len() == HOURS_PER_DAY for column in HOURLY_LISTS
        ).fill_null(False).alias("has_24_hours"),
        hourly_sales.list.eval(
            pl.element().is_finite().fill_null(False)
        ).list.all().fill_null(False).alias("has_known_hourly_sales"),
        hourly_status.list.eval(
            pl.element().is_in([0, 1]).fill_null(False)
        ).list.all().fill_null(False).alias("has_known_hourly_stock"),
    ).with_columns(
        (
            (hourly_sales.list.sum() - pl.col("sale_amount")).abs() <= 1e-6
        ).fill_null(False).alias("hourly_sales_match_daily"),
        (
            open_status.list.sum() == pl.col("stock_hour6_22_cnt")
        ).fill_null(False).alias("hourly_stock_matches_daily"),
    ).with_columns(
        pl.all_horizontal(
            "has_24_hours",
            "has_known_hourly_sales",
            "has_known_hourly_stock",
            "hourly_sales_match_daily",
            "hourly_stock_matches_daily",
        ).alias("is_complete_day"),
    )

    quality = days.select(
        pl.len().alias("days"),
        pl.struct(KEYS).n_unique().alias("unique_days"),
        pl.any_horizontal(pl.col(KEYS).is_null()).sum().alias("missing_keys"),
        (~pl.col("has_24_hours")).sum().alias("invalid_hour_counts"),
        (~pl.col("has_known_hourly_sales")).sum().alias("unknown_sales_days"),
        (~pl.col("has_known_hourly_stock")).sum().alias("unknown_stock_days"),
        (~pl.col("hourly_sales_match_daily")).sum().alias("sales_mismatch_days"),
        (~pl.col("hourly_stock_matches_daily")).sum().alias("stock_mismatch_days"),
        (~pl.col("is_complete_day")).sum().alias("incomplete_days"),
    ).collect(engine="streaming").row(0, named=True)
    if quality["days"] != quality["unique_days"] or quality["missing_keys"]:
        raise ValueError(f"Missing or duplicate daily keys: {quality}")

    daily = days.drop(HOURLY_LISTS)
    # Explode all three lists together to keep sales and stock aligned by hour.
    hourly = (
        days.filter(pl.col("has_24_hours"))
        .select(
            *KEYS, "split", "third_category_id", "is_complete_day", *HOURLY_LISTS,
            pl.int_ranges(0, HOURS_PER_DAY, dtype=pl.UInt8).alias("hour"),
        )
        .explode(["hour", *HOURLY_LISTS])
        .rename({"hours_sale": "hourly_sales", "hours_stock_status": "stock_status"})
        .with_columns(
            pl.when(pl.col("stock_status").is_in([0, 1]))
            .then(pl.col("stock_status") == 1)
            .otherwise(None)
            .alias("is_stockout"),
        )
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Finish writing both files before publishing the results.
    with TemporaryDirectory(dir=OUTPUT_DIR) as temp_dir:
        temp_dir = Path(temp_dir)
        daily.sink_parquet(temp_dir / "daily.parquet")
        hourly.sink_parquet(temp_dir / "hourly.parquet")
        for filename in ("daily.parquet", "hourly.parquet"):
            (temp_dir / filename).replace(OUTPUT_DIR / filename)

    hourly_rows = (quality["days"] - quality["invalid_hour_counts"]) * HOURS_PER_DAY
    print(f"Prepared {quality['days']:,} daily rows and {hourly_rows:,} hourly rows")
    for check, count in quality.items():
        print(f"{check}: {count:,}")
    print(f"Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
