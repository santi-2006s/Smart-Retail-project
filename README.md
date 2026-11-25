# Smart Retail Demand Forecasting

Smart Retail explores next-day demand forecasting for grocery replenishment at the store–product level. When an item goes out of stock, its recorded sales can understate demand. The project starts by measuring stockouts and will compare forecasts trained on observed sales with forecasts trained on demand estimates that account for stockouts.

## Current progress

- **Data ingestion** downloads the official train and evaluation Parquet files from [FreshRetailNet-50K by Dingdong-Inc](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K).
- **Exploratory analysis** uses Pandas to validate the data and compare hourly sales with stockout rates. It also summarizes stockouts by store, product, and weekday, with examples from peak hours and late in the day.
- **Early finding**: 44.3% of training store–product–days had at least one stockout hour between 06:00 and 21:59.
- **Preprocessing** creates daily and hourly Parquet files and flags incomplete days.
- **Demand recovery** uses historical in-stock hourly medians by store, product, weekday, and hour. Each weekly run uses history before that week.
- **Validation (June 19–25, 2024)** scored 350,000 rows. Seven-day lag MAE was 0.493370 using observed sales and 0.470175 using recovered demand. Both were scored against observed validation sales.
- **Next experiment** trains two forecasts on the same features and rows, with `sale_amount` and `estimated_daily_demand` as targets. Compare errors on validation days without stockouts.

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

In JupyterLab, open `notebooks/EDA.ipynb`, select the environment created above, and run all cells. Run `notebooks/Baseline.ipynb` for the forecast comparison. Downloads go into `data/raw/data/` and generated Parquet files into `data/processed/`.

## Project files

| File | Purpose |
| --- | --- |
| [Scripts/download.py](Scripts/download.py) | Download the dataset |
| [notebooks/EDA.ipynb](notebooks/EDA.ipynb) | Validate and explore sales and stockouts |
| [DATA.md](DATA.md) | Dataset columns, data types, and quality checks |
| [requirements.txt](requirements.txt) | Pinned Python dependencies |
| [smart-retail-roadmap.html](smart-retail-roadmap.html) | Interactive project roadmap. Open it in a browser |
