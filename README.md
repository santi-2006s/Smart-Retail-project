# Smart Retail Demand Forecasting

Smart Retail explores next-day demand forecasting for grocery replenishment at the store–product level. When an item goes out of stock, its recorded sales can understate demand. The project estimates lost sales and compares forecasts trained on observed sales with forecasts trained on recovered demand.

## Current progress

- **Data ingestion** downloads the official train and evaluation Parquet files from [FreshRetailNet-50K by Dingdong-Inc](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K).
- **Exploratory analysis** uses Pandas to validate the data and compare hourly sales with stockout rates. It also summarizes stockouts by store, product, and weekday, with examples from peak hours and late in the day.
- **Early finding**: 44.3% of training store–product–days had at least one stockout hour between 06:00 and 21:59.
- **Preprocessing** creates daily and hourly Parquet files and flags incomplete days.
- **Demand recovery** uses historical in-stock hourly medians by store, product, weekday, and hour. Each weekly run uses history before that week.
- **Seasonal naïve validation (May 2–June 25, 2024)** compares 7-day lags of observed sales and recovered demand on 2,750,000 rows. MAE moved from 0.460983 to 0.461076 overall and from 0.443714 to 0.432564 on days without recorded stockouts, a 2.51% reduction for that group.
- **LightGBM pilot (June 19–25, 2024)** samples 200 store–product pairs. Both runs use the same training rows, observed-sales lags (1, 7, and 14 days), and weekday. The training target is either `sale_amount` or `estimated_daily_demand`.

| Validation group | Rows | Seasonal naïve MAE | LightGBM observed MAE | LightGBM recovered MAE |
| --- | ---: | ---: | ---: | ---: |
| All days | 1,400 | 0.4600 | 0.3954 | 0.3975 |
| No recorded stockouts | 799 | 0.4158 | 0.3670 | 0.3572 |

Both experiments score against observed sales. The no-stockout group uses records from 06:00 to 21:59, when stock status is available. In the LightGBM pilot, recovery reduced MAE by approximately 2.67% on that group and increased it by approximately 0.53% overall.

**Next experiment**: expand LightGBM validation to more store–product pairs and multiple weeks to measure how consistently recovery improves forecasts before tuning the recovery method.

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
.\.venv\Scripts\python.exe Scripts/recover.py
.\.venv\Scripts\python.exe -m jupyterlab
```

In JupyterLab, select the environment created above and run `notebooks/EDA.ipynb`, `notebooks/Baseline.ipynb`, and `notebooks/Modeling.ipynb`. Downloads go into `data/raw/data/`, generated Parquet files go into `data/processed/`, and the baseline notebook writes metrics to `reports/baseline/`.

## Project files

| File | Purpose |
| --- | --- |
| [Scripts/download.py](Scripts/download.py) | Download the dataset |
| [notebooks/EDA.ipynb](notebooks/EDA.ipynb) | Validate and explore sales and stockouts |
| [notebooks/Baseline.ipynb](notebooks/Baseline.ipynb) | Evaluate seasonal naïve forecasts before and after recovery |
| [notebooks/Modeling.ipynb](notebooks/Modeling.ipynb) | Compare LightGBM training targets |
| [DATA.md](DATA.md) | Dataset columns, data types, and quality checks |
| [requirements.txt](requirements.txt) | Pinned Python dependencies |
| [smart-retail-roadmap.html](smart-retail-roadmap.html) | Interactive project roadmap. Open it in a browser |
