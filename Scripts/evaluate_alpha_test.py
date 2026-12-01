"""Evaluate fixed recovery strength on the provided evaluation split."""
import argparse
import json
from pathlib import Path

import pandas as pd

from recover import METHODS

ROOT = Path(__file__).resolve().parents[1]


def evaluate(method="median", alpha=0.5):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    notebook = json.loads((ROOT / "notebooks" / "Modeling.ipynb").read_text(encoding="utf-8"))
    namespace = {"display": lambda *args: None}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        source = source.replace("root = Path.cwd()", f"root = Path({str(ROOT)!r})")
        if index == 1:
            source = source.replace('recovery_method = "median"', f"recovery_method = {method!r}")
            source = source.replace('pd.Timestamp("2024-06-19")', 'pd.Timestamp("2024-06-26")')
            source = source.replace('pd.Timestamp("2024-06-26")  #', 'pd.Timestamp("2024-07-03")  #')
        if index == 3:
            source = source.replace('val_start - pd.Timedelta(days=1)', 'pd.Timestamp("2024-06-18")')
        if index == 7:
            source = source.replace('    filters=[("split", "==", "train")],\n', '')
        if index == 13:
            source = f'train["estimated_daily_demand"] = train["sale_amount"] + {alpha} * (train["estimated_daily_demand"] - train["sale_amount"])\n' + source
        exec(compile(source, f"Modeling cell {index}", "exec"), namespace)
    predictions = namespace["predictions"]
    assert predictions["dt"].min() == pd.Timestamp("2024-06-26")
    assert predictions["dt"].max() == pd.Timestamp("2024-07-02")
    metrics = namespace["metrics"]
    baseline = metrics.loc[metrics["model"].eq("lightgbm_observed")].set_index("group")["mae"]
    metrics["baseline_mae"] = metrics["group"].map(baseline)
    metrics["improvement_pct"] = 100 * (metrics["baseline_mae"] - metrics["mae"]) / metrics["baseline_mae"]
    folder = ROOT / "reports" / "modeling" / f"{method}_alpha_{alpha:g}_test"
    folder.mkdir(parents=True, exist_ok=True)
    metrics.insert(0, "recovery_method", method)
    metrics.to_csv(folder / "metrics.csv", index=False)
    predictions.to_parquet(folder / "predictions.parquet", index=False)
    namespace["cohort"].to_csv(folder / "cohort.csv", index=False)
    config = {
        "alpha": alpha, "method": method, "pairs": len(namespace["cohort"]),
        "train_start": str(namespace["train"]["dt"].min().date()),
        "train_end": str(namespace["train"]["dt"].max().date()),
        "test_start": "2024-06-26", "test_end": "2024-07-02",
        "features": namespace["features"], "parameters": namespace["model"].get_params(),
        "evaluation": "Daily forecasts using observed previous-day sales, including earlier evaluation days",
        "selection": "Alpha fixed by user before this evaluation",
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))
    return metrics, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=[*METHODS, "all"], default="median")
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()
    method = args.method
    methods = METHODS if method == "all" else (method,)
    results = []
    reference = None
    for method in methods:
        metrics, predictions = evaluate(method, args.alpha)
        baseline = predictions.drop(columns="lightgbm_recovered").reset_index(drop=True)
        if reference is not None:
            pd.testing.assert_frame_equal(reference, baseline)
        reference = baseline
        results.append(metrics)
    if len(results) > 1:
        pd.concat(results, ignore_index=True).to_csv(
            ROOT / "reports" / "modeling" / f"alpha_{args.alpha:g}_test_comparison.csv", index=False
        )
