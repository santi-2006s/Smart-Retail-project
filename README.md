# Smart Retail Demand Forecasting

Smart Retail explores next-day demand forecasting for grocery replenishment at the store–product level. When an item goes out of stock, its recorded sales can understate demand. The project estimates lost sales and compares forecasts trained on observed sales with forecasts trained on recovered demand.

## Does adjusting the training target improve forecasts?

**Yes. With the same LightGBM features, adjusting the training target reduced test MAE by 2.76% and WAPE from 28.51% to 27.72%** on 206,562 store–product–days with no recorded stockouts during monitored hours. The adjusted target adds half the lost sales estimated by median recovery to observed sales. Both models were scored against observed sales.

| Change from the observed-sales model | Test group | MAE reduction | WAPE before → after |
| --- | --- | ---: | ---: |
| Adjust target only (A → B) | All 350,000 rows | 1.32% | 31.93% → 31.51% |
| Adjust target only (A → B) | No recorded stockouts | 2.76% | 28.51% → 27.72% |
| Adjust target and add recovered-demand history (A → D) | All 350,000 rows | 2.26% | 31.93% → 31.21% |
| Adjust target and add recovered-demand history (A → D) | No recorded stockouts | 4.05% | 28.51% → 27.35% |

When both models already used recovered-demand history (C → D), adjusting the target reduced test MAE by 2.57% on days with no recorded stockouts. [Full validation and test results](reports/modeling/target_ablation/README.md)

## Current progress

- **Data ingestion** downloads the official train and evaluation Parquet files from [FreshRetailNet-50K by Dingdong-Inc](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K).
- **Exploratory analysis** uses Pandas to validate the data and compare hourly sales with stockout rates. It also summarizes stockouts by store, product, and weekday, with examples from peak hours and late in the day.
- **Early finding**: 44.3% of training store–product–days had at least one stockout hour between 06:00 and 21:59.
- **Preprocessing** creates daily (`4,850,000` rows) and hourly (`116,400,000` rows) Parquet files and flags incomplete days.
- **Demand recovery** compares four causal hourly estimators (`median`, `mean`, `adjusted_mean`, and right-censored exponential `em`) grouped by store, product, weekday, and hour. Each weekly run uses history strictly before that week.
- **Simulated stockout benchmark (June 19–25, 2024, 2,000 pairs)** masks real in-stock hours to measure hourly MAE and total bias: `median` achieved the lowest hourly MAE (`0.0550`, `-43.73%` bias), while `adjusted_mean` (`0.0644`, `-1.87%` bias) and `em` (`0.0665`, `+1.86%` bias) tracked total volume more closely.
- **Seasonal naïve comparison** compares 7-day lags of observed sales and recovered demand across all four recovery methods. Median recovery improved forecasts on days without recorded stockouts in both splits. Its overall effect varied by split.
  - **Multi-week validation (May 2–June 25, 2024, 2,750,000 rows)**: `median` moved MAE from `0.460983` to `0.461076` (`+0.02%`, WAPE `43.42% -> 43.42%`) overall and from `0.443714` to `0.432564` (`-2.51%`, WAPE `43.08% -> 42.00%`) on days without recorded stockouts, while `mean`, `adjusted_mean`, and `em` increased overall MAE by `3.09%–5.23%`.
  - **Official evaluation split (June 26–July 2, 2024, 350,000 rows)**: `median` reduced MAE from `0.499071` to `0.490301` (`-1.76%`, WAPE `41.83% -> 41.10%`) overall and from `0.481350` to `0.458421` (`-4.76%`, WAPE `38.91% -> 37.06%`) on no-stockout days.
- **Full-cohort LightGBM evaluation (`eval.parquet`, June 26–July 2, 2024)** expands modeling from the initial 200-pair pilot to all **50,000** store–product pairs (**350,000** scored rows). Adding recovery-aware lags, rolling/in-stock baselines, calendar/promotion/weather features, and category IDs improves both observed and recovered models and unlocks consistent gains from demand recovery across both evaluation groups (`alpha = 0.5` shown below):

| Model | Group | Rows | MAE | WAPE (%) | %MAE vs Seasonal naïve | %MAE vs Upgraded observed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Seasonal naïve | All days | 350,000 | 0.4991 | 41.83% | 0.00% | +31.01% |
| LightGBM basic (observed, 4 features) | All days | 350,000 | 0.4094 | 34.32% | -17.96% | +7.48% |
| LightGBM upgraded (observed) | All days | 350,000 | 0.3809 | 31.93% | -23.67% | 0.00% |
| **LightGBM upgraded (`median`, `alpha=0.5`)** | **All days** | **350,000** | **0.3723** | **31.21%** | **-25.40%** | **-2.26%** |
| Seasonal naïve | No recorded stockouts | 206,562 | 0.4813 | 38.91% | 0.00% | +36.48% |
| LightGBM basic (observed, 4 features) | No recorded stockouts | 206,562 | 0.3882 | 31.38% | -19.35% | +10.07% |
| LightGBM upgraded (observed) | No recorded stockouts | 206,562 | 0.3527 | 28.51% | -26.73% | 0.00% |
| **LightGBM upgraded (`median`, `alpha=0.5`)** | **No recorded stockouts** | **206,562** | **0.3384** | **27.35%** | **-29.70%** | **-4.05%** |

All experiments score against observed sales. Each forecast covers a full day. The no-stockout group includes days with no recorded stockout between 06:00 and 21:59. Forecasts for later test days use sales observed on earlier days of the test week. Weather covariates in the upgraded evaluation use the daily values recorded in `eval.parquet` alongside known calendar/discount features.

| Official split | Rows | Date range |
| --- | ---: | --- |
| Train | 4,500,000 | 2024-03-28 to 2024-06-25 |
| Evaluation | 350,000 | 2024-06-26 to 2024-07-02 |

## Reproduce the analysis

From the repository root on Windows with Python 3.12 installed:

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
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m jupyterlab
```

In JupyterLab, select the environment created above to run `notebooks/EDA.ipynb`, `notebooks/Baseline.ipynb`, `notebooks/Modeling.ipynb`, and `notebooks/recovery_experiments.ipynb`. Downloads go into `data/raw/data/`, generated Parquet files go into `data/processed/`, and experiment metrics are saved under `reports/`.

## Project files

| File | Purpose |
| --- | --- |
| [Scripts/download.py](Scripts/download.py) | Download the dataset |
| [Scripts/prepare.py](Scripts/prepare.py) | Build daily and hourly Parquet datasets with quality flags |
| [Scripts/recover.py](Scripts/recover.py) | Run weekly causal demand recovery (`median`, `mean`, `adjusted_mean`, `em`) |
| [Scripts/evaluate_recovery_methods.py](Scripts/evaluate_recovery_methods.py) | Compare all recovery methods with multi-week seasonal naïve validation |
| [Scripts/evaluate_seasonal_test.py](Scripts/evaluate_seasonal_test.py) | Evaluate seasonal naïve forecasts across recovery methods on `eval.parquet` |
| [Scripts/evaluate_upgraded_modeling.py](Scripts/evaluate_upgraded_modeling.py) | Run full 50,000-pair LightGBM ablation across features, `alpha`, and recovery methods |
| [notebooks/EDA.ipynb](notebooks/EDA.ipynb) | Validate and explore sales and stockouts |
| [notebooks/Baseline.ipynb](notebooks/Baseline.ipynb) | Evaluate seasonal naïve forecasts before and after recovery |
| [notebooks/Modeling.ipynb](notebooks/Modeling.ipynb) | Compare LightGBM training targets on the 200-pair pilot |
| [notebooks/recovery_experiments.ipynb](notebooks/recovery_experiments.ipynb) | Benchmark hourly recovery methods under simulated stockouts |
| [DATA.md](DATA.md) | Dataset columns, data types, and quality checks |
| [requirements.txt](requirements.txt) | Pinned Python dependencies |
| [smart-retail-roadmap.html](smart-retail-roadmap.html) | Interactive project roadmap. Open it in a browser |
