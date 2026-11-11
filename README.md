# Smart Retail Demand Forecasting

Smart Retail explores next-day demand forecasting for grocery replenishment at the store–product level. When an item goes out of stock, its recorded sales can understate demand. The project starts by measuring stockouts and will compare forecasts trained on observed sales with forecasts trained on demand estimates that account for stockouts.

## Current progress

- **Data ingestion** downloads the official train and evaluation Parquet files from [FreshRetailNet-50K by Dingdong-Inc](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K).
- **Exploratory analysis** uses Pandas to validate the data and compare hourly sales with stockout rates. It also summarizes stockouts by store, product, and weekday, with examples from peak hours and late in the day.
- **Early finding**: 44.3% of training store–product–days had at least one stockout hour between 06:00 and 21:59.
- **Next steps**: build a seasonal naïve baseline using sales from seven days earlier, then evaluate demand estimates and forecasts with time-based validation. Replenishment simulation and a demo are planned.

| Official split | Rows | Date range |
| --- | ---: | --- |
| Train | 4,500,000 | 2024-03-28 to 2024-06-25 |
| Evaluation | 350,000 | 2024-06-26 to 2024-07-02 |

## Run the EDA

From the repository root on Windows with Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe Scripts/download.py
.\.venv\Scripts\python.exe -m jupyterlab
```

In JupyterLab, open `notebooks/EDA.ipynb`, select the environment created above, and run all cells. The download script saves both splits under `data/raw/data/`.

## Project files

| File | Purpose |
| --- | --- |
| [Scripts/download.py](Scripts/download.py) | Download the dataset |
| [notebooks/EDA.ipynb](notebooks/EDA.ipynb) | Validate and explore sales and stockouts |
| [DATA.md](DATA.md) | Dataset columns, data types, and quality checks |
| [requirements.txt](requirements.txt) | Pinned Python dependencies |
| [smart-retail-roadmap.html](smart-retail-roadmap.html) | Interactive project roadmap. Open it in a browser |
