"""Compare recovery targets with observed-sales LightGBM using Modeling.ipynb."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recover import METHODS

ROOT = Path(__file__).resolve().parents[1]


def main():
    notebook = json.loads((ROOT / "notebooks" / "Modeling.ipynb").read_text(encoding="utf-8"))
    report_root = ROOT / "reports" / "modeling"
    results = []
    reference = None
    for method in METHODS:
        namespace = {"display": lambda *args: None}
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if index == 1:
                source = source.replace("root = Path.cwd()", f"root = Path({str(ROOT)!r})")
                source = source.replace('recovery_method = "median"', f"recovery_method = {method!r}")
            exec(compile(source, f"Modeling.ipynb cell {index}", "exec"), namespace)
        keys = namespace["keys"]
        predictions = namespace["predictions"].sort_values(keys).reset_index(drop=True)
        baseline = predictions[keys + ["sale_amount", "lightgbm_observed"]]
        if reference is None:
            reference = baseline.copy()
        else:
            pd.testing.assert_frame_equal(reference, baseline)
        metrics = namespace["metrics"].copy()
        baseline_mae = metrics.loc[metrics["model"].eq("lightgbm_observed")].set_index("group")["mae"]
        metrics["baseline_mae"] = metrics["group"].map(baseline_mae)
        metrics["improvement_pct"] = 100 * (metrics["baseline_mae"] - metrics["mae"]) / metrics["baseline_mae"].replace(0, np.nan)
        metrics.insert(0, "recovery_method", method)
        folder = report_root / method
        folder.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(folder / "metrics.csv", index=False)
        predictions.to_parquet(folder / "predictions.parquet", index=False)
        namespace["cohort"].to_csv(folder / "cohort.csv", index=False)
        config = {
            "recovery_method": method,
            "seed": namespace["seed"],
            "pairs": len(namespace["cohort"]),
            "train_rows": len(namespace["train"]),
            "val_rows": len(namespace["val"]),
            "validation_start": str(namespace["val_start"].date()),
            "validation_end_exclusive": str(namespace["val_end"].date()),
            "features": namespace["features"],
            "evaluation": "Daily forecasts using observed previous-day sales",
            "model_parameters": namespace["model"].get_params(),
        }
        (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        results.append(metrics)
        print(metrics[["recovery_method", "group", "model", "mae", "improvement_pct"]].to_string(index=False), flush=True)
    pd.concat(results, ignore_index=True).to_csv(report_root / "method_comparison.csv", index=False)


if __name__ == "__main__":
    main()
