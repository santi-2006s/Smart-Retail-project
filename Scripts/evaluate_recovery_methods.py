"""Run the existing seasonal-naive evaluation for every recovery method."""
import json
from pathlib import Path

import pandas as pd

from recover import METHODS

ROOT = Path(__file__).resolve().parents[1]


def main():
    notebook = json.loads((ROOT / "notebooks" / "Baseline.ipynb").read_text(encoding="utf-8"))
    results = []
    for method in METHODS:
        namespace = {"display": lambda *args: None}
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if index == 1:
                source = source.replace("project_root = Path.cwd()", f"project_root = Path({str(ROOT)!r})")
                source = source.replace('recovery_method = "median"', f"recovery_method = {method!r}")
                source = source.replace("from IPython.display import display", "")
            exec(compile(source, f"Baseline.ipynb cell {index}", "exec"), namespace)
        result = namespace["overall_results"].copy()
        result.insert(0, "method", method)
        results.append(result)
        print(
            result[[
                "method", "group", "baseline_mae", "recovery_mae",
                "mae_change_pct", "improvement_pct",
                "baseline_wape_pct", "recovery_wape_pct", "wape_difference_pct",
            ]].to_string(index=False),
            flush=True,
        )
    combined = pd.concat(results, ignore_index=True)
    combined.to_csv(ROOT / "reports" / "baseline" / "method_comparison.csv", index=False)


if __name__ == "__main__":
    main()
