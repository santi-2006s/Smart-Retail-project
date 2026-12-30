# LightGBM Target Ablation with Median Recovery

Changing only the training target on upgraded observed features (`A -> B`) lowers test MAE by **2.76%** on days with no recorded stockouts. When both models already include recovered-history features (`C -> D`), changing only the target lowers test MAE by **2.57%**. Both pairs also improve on the validation week.

## Results

| Split | Arm | All-Days MAE | All-Days WAPE | No-Stockout MAE | No-Stockout WAPE |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | A | 0.367434 | 30.71% | 0.338650 | 28.69% |
| Validation | B | 0.364249 | 30.45% | 0.332467 | 28.17% |
| Validation | C | 0.366927 | 30.67% | 0.337633 | 28.61% |
| Validation | D | 0.364076 | 30.43% | 0.330704 | 28.02% |
| Test | A | 0.380928 | 31.93% | 0.352685 | 28.51% |
| Test | B | 0.375890 | 31.51% | 0.342947 | 27.72% |
| Test | C | 0.377138 | 31.61% | 0.347320 | 28.07% |
| Test | D | 0.372311 | 31.21% | 0.338404 | 27.35% |

| Split | Target-Only Pair | All-Days MAE Change | No-Stockout MAE Change |
| --- | --- | ---: | ---: |
| Validation | A -> B | -0.87% | **-1.83%** |
| Validation | C -> D | -0.78% | **-2.05%** |
| Test | A -> B | -1.32% | **-2.76%** |
| Test | C -> D | -1.28% | **-2.57%** |

Percentage changes are computed from unrounded values as `100 * (MAE_after / MAE_before - 1)`.

## Experiment Design

| Arm | Features | Training Target |
| --- | --- | --- |
| A | 35 upgraded observed features | `sale_amount` |
| B | Same as A | `sale_amount + 0.5 * (estimated_daily_demand - sale_amount)` |
| C | Same as A + 6 recovered-history features | `sale_amount` |
| D | Same as C | Same as B |

All four arms train and score on identical rows across all 50,000 store-product pairs using the same LightGBM settings and `random_state = 42`.

| Split | Train Range (2024) | Train Rows | Eval Range (2024) | All Days | No Stockout |
| --- | --- | ---: | --- | ---: | ---: |
| Validation | Apr 25 - Jun 18 | 2,750,000 | Jun 19 - Jun 25 | 350,000 | 198,987 |
| Test | Apr 25 - Jun 25 | 3,100,000 | Jun 26 - Jul 2 | 350,000 | 206,562 |

Every arm is scored against `sale_amount`, using `stock_hour6_22_cnt == 0` for the no-stockout subset. Lag and rolling features use strictly past days (including earlier days within the evaluation week, matching the main script), and median recovery profiles use only history strictly before each recovery week.

## Reproduction Check Against Prior Report

Arms A (both splits) and D (validation) match the prior report exactly. On test Arm D, MAE differs by `+2.53e-7` (all days) and `+3.60e-7` (no stockouts), matching at 6 decimal places for MAE and 2 decimal places for WAPE.

Comparing Parquet files generated across separate runs showed floating-point differences in median recovery up to `7.1e-15`. While `float32` training targets were identical, near-zero rolling mean residuals differed on 8 training rows and 21 test rows in `rec_roll_mean_7`. Swapping only those 29 values reproduced the earlier run bit-for-bit (`0.3384041055` vs. `0.3386610446`), confirming floating-point rolling residuals as the sole source of the sub-1e-6 difference.

## Reproduce

```powershell
.\.venv\Scripts\python.exe Scripts/evaluate_upgraded_modeling.py --target-ablation
```

Artifacts in this folder:
- [metrics.csv](metrics.csv) — MAE, WAPE, bias, and row counts for all four arms
- [target_comparisons.csv](target_comparisons.csv) — paired `A -> B` and `C -> D` deltas
- [reproduction_check.csv](reproduction_check.csv) — exact comparison of A and D against `reports/modeling/upgraded/metrics.csv`
- [config.json](config.json) — features, hyperparameters, and date windows
