"""Evaluate median recovery strength with rolling validation and a final comparison."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0, 0.25, 0.5, 0.75, 1)


def main():
    notebook = json.loads((ROOT / "notebooks" / "Modeling.ipynb").read_text(encoding="utf-8"))
    namespace = {"display": lambda *args: None}
    for index in (1, 3, 5, 7, 9):
        source = "".join(notebook["cells"][index]["source"])
        source = source.replace("root = Path.cwd()", f"root = Path({str(ROOT)!r})")
        exec(compile(source, f"Modeling cell {index}", "exec"), namespace)
    keys = namespace["keys"]
    features = namespace["features"]
    data = namespace["model_data"]
    recovered = namespace["recovered"]
    folder = ROOT / "reports" / "modeling" / "median_alpha"
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    predictions = []
    periods = [
        ("validation", "2024-05-30", "2024-06-06"),
        ("validation", "2024-06-06", "2024-06-13"),
        ("validation", "2024-06-13", "2024-06-19"),
        ("test", "2024-06-19", "2024-06-26"),
    ]
    for split, start, end in periods:
        train = data.loc[data["dt"] < start].merge(recovered, on=keys, validate="one_to_one")
        val = data.loc[data["dt"].between(start, end, inclusive="left")].copy()
        assert train["dt"].max() < val["dt"].min()
        loss = train["estimated_daily_demand"] - train["sale_amount"]
        for alpha in ALPHAS:
            model = LGBMRegressor(objective="regression_l1", n_estimators=100, random_state=42, verbosity=-1)
            model.fit(train[features], train["sale_amount"] + alpha * loss)
            result = val[keys + ["sale_amount", "stock_hour6_22_cnt"]].copy()
            result["prediction"] = model.predict(val[features]).clip(min=0)
            result["alpha"] = alpha
            result["split"] = split
            result["fold_start"] = start
            predictions.append(result)
            for group, scored in (
                ("all_days", result),
                ("no_stockout", result.loc[result["stock_hour6_22_cnt"].eq(0)]),
            ):
                assert len(scored) and scored["prediction"].notna().all()
                errors = (scored["prediction"] - scored["sale_amount"]).abs()
                records.append({
                    "split": split, "fold_start": start, "fold_end_exclusive": end,
                    "alpha": alpha, "group": group, "rows_scored": len(scored),
                    "error_sum": errors.sum(), "mae": errors.mean(),
                })
    weekly = pd.DataFrame(records)
    metrics = weekly.groupby(["split", "alpha", "group"], as_index=False)[["rows_scored", "error_sum"]].sum()
    metrics["mae"] = metrics["error_sum"] / metrics["rows_scored"]
    baseline = metrics.loc[metrics["alpha"].eq(0), ["split", "group", "mae"]].rename(columns={"mae": "baseline_mae"})
    metrics = metrics.merge(baseline, on=["split", "group"], validate="many_to_one")
    metrics["improvement_pct"] = 100 * (metrics["baseline_mae"] - metrics["mae"]) / metrics["baseline_mae"].replace(0, np.nan)
    validation = metrics.loc[metrics["split"].eq("validation")]
    selected = validation.loc[validation.groupby("group")["mae"].idxmin(), ["group", "alpha"]]
    selected_test = metrics.loc[metrics["split"].eq("test")].merge(selected, on=["group", "alpha"])
    weekly.to_csv(folder / "weekly_metrics.csv", index=False)
    metrics.to_csv(folder / "metrics.csv", index=False)
    selected_test.to_csv(folder / "selected_test_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(folder / "predictions.parquet", index=False)
    namespace["cohort"].to_csv(folder / "cohort.csv", index=False)
    config = {
        "alphas": ALPHAS, "features": features, "seed": 42, "pairs": len(namespace["cohort"]),
        "periods": periods, "model_parameters": model.get_params(),
        "selection": "Lowest pooled validation MAE separately for each evaluation group",
        "limitation": "Final comparison dates were already examined in prior experiments; this is not an untouched holdout.",
        "forecast": "Daily forecasts using observed prior-day sales",
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))
    print("Selected using validation:")
    print(selected_test.to_string(index=False))


if __name__ == "__main__":
    main()
