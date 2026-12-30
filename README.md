# Smart Retail Demand Forecasting

Smart Retail evaluates whether recovering lost sales from stockout hours improves next-day grocery demand forecasting at the store-product level.

In this dataset, 44.3% of training store-product-days have at least one stockout hour between 06:00 and 21:59. When an item runs out of stock, recorded `sale_amount` understates actual demand. Training a forecasting model directly on observed sales teaches it to under-predict, which leads to repeated under-ordering.

## Summary of Results

Using causal hourly demand recovery (Polars) across all 50,000 store-product pairs and evaluating LightGBM on the official 350,000-row test week (`eval.parquet`, June 26 to July 2, 2024):

- **Forecast accuracy (no recorded stockouts, 206,562 rows):** Switching from observed-sales LightGBM (Arm A) to recovered-demand LightGBM with `median` recovery at `alpha = 0.5` (Arm D) lowers test MAE by 4.05% (`0.3527` to `0.3384`) and WAPE by 1.15 percentage points (`28.51%` to `27.35%`). That is a 29.70% MAE reduction over the 7-day seasonal naive baseline.
- **Isolating the target effect:** Changing only the training target while keeping the exact same 35 observed features (Arm A to B) lowers test MAE by 2.76% on no-stockout days and 1.32% across all 350,000 rows.
- **Replenishment cost impact:** Under a 3:1 stockout-to-overstock unit cost ratio, Arm D reduces weekly asymmetric inventory cost by 9.52% on no-stockout days (9.26% across all days), cuts under-forecasted volume by 6,682 to 12,359 units per week, and raises in-stock fill rate from 80.73% to 83.34%.
- **Where gains concentrate:** On SKUs averaging 6+ stockout hours/day over the prior 28 days, test MAE drops by 15.17% (`0.5925` to `0.5026`).

## Dataset and Leakage Controls

The data comes from [FreshRetailNet-50K by Dingdong-Inc](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (`4,850,000` daily rows and `116,400,000` hourly rows across 50,000 store-product pairs). Full column definitions and preprocessing checks are documented in [DATA.md](DATA.md).

| Split | Rows | Date Range | Purpose |
| --- | ---: | --- | --- |
| Train warm-up | 1,400,000 | 2024-03-28 to 2024-04-24 | Initial 4-week history for causal hourly profiles |
| Train window | 2,750,000 / 3,100,000 | 2024-04-25 to 2024-06-18 (Val) / 06-25 (Test) | Model training |
| Validation week | 350,000 (198,987 no-stockout) | 2024-06-19 to 2024-06-25 | Recovery method and `alpha` selection |
| Official test (`eval.parquet`) | 350,000 (206,562 no-stockout) | 2024-06-26 to 2024-07-02 | Final holdout evaluation |

To prevent leakage across the pipeline:

- All train/validation/test splits are strictly chronological (`train.dt.max() < eval.dt.min()`).
- Weekly demand recovery (`Scripts/recover.py`) builds hourly `(store_id, product_id, weekday, hour)` profiles using only days strictly before the target week (`dt < week_start`). Hours outside 06:00-21:59 are unmonitored and never treated as in-stock.
- Every lag and rolling feature shifts by at least 1 day within each `(store_id, product_id)` pair before aggregation.
- Every model is scored against actual `sale_amount`, never against estimated demand. The primary evaluation subset filters to `stock_hour6_22_cnt == 0` so recorded sales reflect uncensored demand.

## Methodology and Experiment Results

We tested four causal hourly recovery estimators (`median`, `mean`, `adjusted_mean`, and right-censored exponential `em`; see [reports/em_recovery.md](reports/em_recovery.md)) and compared models from Seasonal Naive to LightGBM with blended training targets:

`y_train = sale_amount + alpha * (estimated_daily_demand - sale_amount)`

### Official Test Benchmark (`eval.parquet`, June 26 - July 2, 2024)

| Model | Group | Rows | MAE | WAPE (%) | Bias (%) | %MAE vs. Seasonal Naive | %MAE vs. Upgraded Observed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal naive (`lag_7`) | All days | 350,000 | 0.4991 | 41.83% | +0.28% | 0.00% | +31.01% |
| LightGBM basic (observed, 4 features) | All days | 350,000 | 0.4094 | 34.32% | -4.61% | -17.96% | +7.48% |
| LightGBM upgraded (observed, Arm A) | All days | 350,000 | 0.3809 | 31.93% | -7.86% | -23.67% | 0.00% |
| **LightGBM upgraded (`median`, `alpha=0.5`, Arm D)** | **All days** | **350,000** | **0.3723** | **31.21%** | **-2.67%** | **-25.40%** | **-2.26%** |
| Seasonal naive (`lag_7`) | No recorded stockouts | 206,562 | 0.4813 | 38.91% | -0.77% | 0.00% | +36.48% |
| LightGBM basic (observed, 4 features) | No recorded stockouts | 206,562 | 0.3882 | 31.38% | -6.34% | -19.35% | +10.07% |
| LightGBM upgraded (observed, Arm A) | No recorded stockouts | 206,562 | 0.3527 | 28.51% | -10.03% | -26.73% | 0.00% |
| **LightGBM upgraded (`median`, `alpha=0.5`, Arm D)** | **No recorded stockouts** | **206,562** | **0.3384** | **27.35%** | **-5.96%** | **-29.70%** | **-4.05%** |

### Target Ablation (Separating Target Effect from Feature Effect)

| Comparison | Test Group | MAE Change | WAPE Before -> After |
| --- | --- | ---: | ---: |
| Target only, observed features (`A -> B`) | All 350,000 rows | -1.32% | 31.93% -> 31.51% |
| Target only, observed features (`A -> B`) | No recorded stockouts | -2.76% | 28.51% -> 27.72% |
| Target only, with recovered history (`C -> D`) | No recorded stockouts | -2.57% | 28.07% -> 27.35% |
| Target + recovered history (`A -> D`) | No recorded stockouts | -4.05% | 28.51% -> 27.35% |

Detailed validation and test ablation tables are in [reports/modeling/target_ablation/README.md](reports/modeling/target_ablation/README.md).

![Model WAPE Comparison](reports/figures/model_comparison.svg)

## Replenishment Cost Policy

In fresh grocery replenishment, stockouts (lost margin and customer churn) cost more per unit than overstock or spoilage. Scoring Arm D against Arm A with an asymmetric Newsvendor cost (`c_stockout * max(y - yhat, 0) + c_overstock * max(yhat - y, 0)`):

| Evaluation Group | Stockout : Overstock Ratio | Cost Reduction | Under-Forecast Units Reduced / Week | In-Stock Fill Rate (A -> D) |
| --- | :---: | ---: | ---: | ---: |
| No recorded stockouts (206,562 rows) | 1 : 1 | 4.05% | 6,682 | 80.73% -> 83.34% |
| No recorded stockouts (206,562 rows) | 2 : 1 | 7.89% | 6,682 | 80.73% -> 83.34% |
| No recorded stockouts (206,562 rows) | 3 : 1 | 9.52% | 6,682 | 80.73% -> 83.34% |
| No recorded stockouts (206,562 rows) | 5 : 1 | 11.00% | 6,682 | 80.73% -> 83.34% |
| All test days (350,000 rows) | 3 : 1 | 9.26% | 12,359 | 80.10% -> 83.06% |

Based on these results, `median` recovery at `alpha = 0.5` is the recommended replenishment forecast input, with the largest operational impact on high-turnover and frequently stocked-out SKUs.

![Business Cost Savings](reports/figures/business_cost_savings.svg)

## What Did Not Work and Error Analysis

Several approaches underperformed or showed clear trade-offs:

1. **Full recovery (`alpha = 1.0`) over-predicts on all days.** Setting `alpha = 1.0` lowers no-stockout MAE slightly further (`0.3330`), but flips all-days bias positive (`+2.22%`) and worsens all-days MAE (`0.3758` vs. `0.3723` at `alpha = 0.5`). Half-strength blending (`alpha = 0.5`) keeps the gain without over-ordering.
2. **Higher-variance estimators hurt the simple baseline.** In simulated stockout benchmarks, `adjusted_mean` (`-1.87%` bias) and `em` (`+1.86%` bias) matched total volume better than `median` (`-43.73%` bias). However, their higher variance increased multi-week Seasonal Naive MAE by `3.09%-5.23%`. Inside upgraded LightGBM at `alpha = 0.5`, all four methods land within `0.3383-0.3388` no-stockout MAE, so `median` remains the simplest and most reliable option.
3. **Basic 4-feature LightGBM saw negligible gain from recovery.** Without rolling stockout and in-stock history, switching the target on the 4-feature model moved all-days test MAE by `+0.09%`. Recovery-aware history features (`rec_roll_mean_7` is the top feature by gain) were needed to make target recovery effective.

![Alpha Tradeoff](reports/figures/alpha_tradeoff.svg)

### Error Breakdown (Test Eval, No Recorded Stockouts)

- **Historical stockout frequency (28-day average):** Gains grow monotonically with prior stockout exposure: `0h/day` (`-1.08%`), `0-2h/day` (`-2.69%`), `2-6h/day` (`-4.10%`), and `6h+/day` (`-15.17%` MAE, `0.5925 -> 0.5026`).
- **Forecast horizon (Days 1-7):** Arm D beats Arm A on 6 of 7 days (Day 6 is flat at `+0.06%`), with the largest reductions during weekend demand spikes on Day 4 (`-7.03%`) and Day 5 (`-8.82%` MAE, `-2.86 pp` WAPE).
- **Sales volume and category:** Top-volume SKUs (`> 3.0 units/day`) see an 8.88% MAE drop (`WAPE 19.33% -> 17.61%`). All 7 `management_group_id` groups improve, led by Group 6 (`-5.91%` MAE, 66.4% of volume). Low-stockout Groups 4 and 5 show mild positive bias (`+5.70%` and `+2.57%`), suggesting category-level `alpha` tuning as a practical next step.

![Error Diagnostics](reports/figures/error_diagnostics.svg)

## Drift Monitoring, Production Plan, and Limitations

Comparing the training window (`2024-04-25` to `2024-06-25`) against the test week (`2024-06-26` to `2024-07-02`) with PSI and two-sample KS tests (`src/drift.py`):

- **Demand and lag features are stable (`PSI < 0.10`):** `obs_roll_mean_7` (`0.044`), `rec_roll_mean_7` (`0.032`), `lag_7` (`0.027`), and `discount` (`0.026`).
- **Weather covariates show seasonal shift (`PSI >= 0.25`):** `avg_temperature` shifts from `24.0 C` to `29.0 C` (`PSI = 10.32`), alongside `precpt` (`1.75`) and `avg_humidity` (`1.64`), reflecting the spring-to-summer transition.

![Feature Importance and Drift](reports/figures/feature_importance_and_drift.svg)

**Production & Retraining Setup:**
- Run weekly causal recovery (`Scripts/recover.py`) as an upstream batch job every Sunday night, then serve daily LightGBM predictions from the updated feature store.
- Monitor weekly PSI on demand lags (alert at `0.10`, retrain at `0.25`) and rolling 7-day bias by `management_group_id` (recalibrate `alpha` if `|bias| > 8%`).
- Retrain LightGBM weekly on a rolling 8-12 week window so seasonal weather shifts do not rely on stale spring splits.

**Limitations:**
- `eval.parquet` contains realized daily weather rather than day-ahead weather forecasts; a production pipeline should feed forecast weather instead.
- Later days in the test week use observed sales from earlier days of that week (next-day replenishment). Multi-day lead times would require direct multi-horizon or recursive models.
- `estimated_daily_demand` is a causal approximation; true demand during stockout hours is never directly observed.

## Project Files and Reproduction

| Path | Description |
| --- | --- |
| [src/metrics.py](src/metrics.py) | Forecast accuracy metrics and Newsvendor asymmetric inventory cost matrix |
| [src/drift.py](src/drift.py) | PSI and KS-test distribution drift checks |
| [src/diagnostics.py](src/diagnostics.py) | Segmented error breakdown helpers |
| [src/plotting.py](src/plotting.py) | Zero-dependency SVG chart generators for `reports/figures/` |
| [app/streamlit_app.py](app/streamlit_app.py) | Interactive Streamlit dashboard for model comparison, cost simulation, error analysis, and drift |
| [Scripts/download.py](Scripts/download.py), [Scripts/prepare.py](Scripts/prepare.py) | Dataset download and daily/hourly Parquet preparation with quality flags |
| [Scripts/recover.py](Scripts/recover.py) | Weekly causal demand recovery (`median`, `mean`, `adjusted_mean`, `em`) |
| [Scripts/evaluate_upgraded_modeling.py](Scripts/evaluate_upgraded_modeling.py) | Full 50,000-pair LightGBM benchmark and 4-arm target ablation |
| [Scripts/evaluate_portfolio_diagnostics.py](Scripts/evaluate_portfolio_diagnostics.py) | Generates cost matrix, error breakdowns, drift report, and SVG figures |
| [notebooks/](notebooks/) | `EDA.ipynb`, `Baseline.ipynb`, `Modeling.ipynb`, `recovery_experiments.ipynb` |
| [tests/](tests/) | Unit tests for recovery, EM censoring, cost metrics, drift, and diagnostics |
| [DATA.md](DATA.md) | Raw and processed dataset schema and quality checks |
| [smart-retail-roadmap.html](smart-retail-roadmap.html) | Interactive project roadmap |

### Run Locally (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe Scripts/download.py
.\.venv\Scripts\python.exe Scripts/prepare.py
foreach ($method in 'median', 'mean', 'adjusted_mean', 'em') {
    .\.venv\Scripts\python.exe Scripts/recover.py --method $method
    if ($LASTEXITCODE -ne 0) { throw "Recovery failed for $method" }
}

.\.venv\Scripts\python.exe Scripts/evaluate_recovery_methods.py
.\.venv\Scripts\python.exe Scripts/evaluate_seasonal_test.py
.\.venv\Scripts\python.exe Scripts/evaluate_upgraded_modeling.py
.\.venv\Scripts\python.exe Scripts/evaluate_upgraded_modeling.py --target-ablation
.\.venv\Scripts\python.exe Scripts/evaluate_portfolio_diagnostics.py

.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```
