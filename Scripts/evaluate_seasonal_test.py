"""Evaluate seven-day seasonal naive with all recovery methods on eval.parquet."""
from datetime import date
from pathlib import Path

import polars as pl

from recover import DAILY_KEYS, METHODS, PROCESSED_DIR, read_data, recover_week

ROOT = Path(__file__).resolve().parents[1]


def main():
    complete = (pl.col("split") == "train") & pl.col("is_complete_day")
    hourly = read_data("hourly").filter(
        complete & pl.col("hour").is_between(6, 21)
    ).with_columns(pl.col("dt").dt.weekday().alias("weekday"))
    daily = read_data("daily").filter(complete)
    actual = pl.read_parquet(ROOT / "data/raw/data/eval.parquet").select(
        *DAILY_KEYS, "sale_amount", "stock_hour6_22_cnt"
    ).with_columns(pl.col("dt").str.to_date())
    assert actual.select(pl.struct(DAILY_KEYS).n_unique()).item() == actual.height
    assert actual["dt"].min() == date(2024, 6, 26)
    assert actual["dt"].max() == date(2024, 7, 2)
    records = []
    reference = None
    for method in METHODS:
        recovered = recover_week(hourly, daily, date(2024, 6, 19), date(2024, 6, 26), method).collect(engine="streaming")
        recovered.write_parquet(PROCESSED_DIR / method / "recovered_2024-06-19.parquet")
        history = recovered.select(
            *DAILY_KEYS,
            pl.col("sale_amount").alias("baseline_prediction"),
            pl.col("estimated_daily_demand").alias("recovery_prediction"),
        ).with_columns(pl.col("dt") + pl.duration(days=7))
        predictions = actual.join(history, on=DAILY_KEYS, how="left", validate="1:1")
        assert predictions["recovery_prediction"].null_count() == 0
        current = predictions.select(*DAILY_KEYS, "baseline_prediction").sort(DAILY_KEYS)
        if reference is not None:
            assert current.equals(reference)
        reference = current
        method_records = []
        for group, data in (
            ("all_days", predictions),
            ("no_stockout", predictions.filter(pl.col("stock_hour6_22_cnt") == 0)),
        ):
            baseline_error = (data["baseline_prediction"] - data["sale_amount"]).abs().sum()
            recovery_error = (data["recovery_prediction"] - data["sale_amount"]).abs().sum()
            total = data["sale_amount"].sum()
            baseline_mae = baseline_error / data.height
            recovery_mae = recovery_error / data.height
            baseline_wape_pct = 100 * baseline_error / total if total else None
            recovery_wape_pct = 100 * recovery_error / total if total else None
            record = {
                "method": method, "alpha": 1, "group": group, "rows_scored": data.height,
                "coverage_pct": 100.0, "actual_sales_sum": total,
                "baseline_mae": baseline_mae,
                "recovery_mae": recovery_mae,
                "mae_difference": recovery_mae - baseline_mae,
                "mae_change_pct": 100 * (recovery_mae - baseline_mae) / baseline_mae if baseline_mae else None,
                "improvement_pct": 100 * (baseline_error - recovery_error) / baseline_error if baseline_error else None,
                "baseline_wape_pct": baseline_wape_pct,
                "recovery_wape_pct": recovery_wape_pct,
                "wape_difference_pct": (
                    recovery_wape_pct - baseline_wape_pct
                    if baseline_wape_pct is not None and recovery_wape_pct is not None
                    else None
                ),
            }
            method_records.append(record)
        folder = ROOT / "reports" / "baseline" / method / "test"
        folder.mkdir(parents=True, exist_ok=True)
        predictions.write_parquet(folder / "predictions.parquet")
        pl.DataFrame(method_records).write_csv(folder / "metrics.csv")
        records.extend(method_records)
        print(method_records, flush=True)
    pl.DataFrame(records).write_csv(ROOT / "reports/baseline/test_method_comparison.csv")


if __name__ == "__main__":
    main()

