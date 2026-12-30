# FreshRetailNet-50K Dataset

Each row represents one store-product-day (`store_id`, `product_id`, `dt`). Alongside daily totals and context covariates, each row stores two 24-element hourly arrays ordered from 00:00 to 23:00.

## Raw Schema

| Column | Type | Description |
| --- | --- | --- |
| `city_id`, `store_id`, `product_id` | `int64` | Categorical IDs for city, store, and product |
| `dt` | `string` | Sale date in `YYYY-MM-DD` format (e.g., `2024-03-28`) |
| `management_group_id` | `int64` | High-level product management group ID |
| `first_category_id`, `second_category_id`, `third_category_id` | `int64` | Product category hierarchy (levels 1 to 3) |
| `sale_amount` | `float64` | Total daily recorded sales (scaled by a constant factor by the dataset publisher) |
| `hours_sale` | `list<float64>` | 24 hourly sales values on the same scale; sum matches `sale_amount` up to floating-point rounding |
| `hours_stock_status` | `list<int64>` | 24 hourly stock flags (`1` = out of stock, `0` = in stock) |
| `stock_hour6_22_cnt` | `int32` | Number of stockout hours between 06:00 and 21:59 (range `0` to `16`) |
| `discount` | `float64` | Price ratio paid (`1.0` = full price, `0.9` = 10% discount) |
| `holiday_flag`, `activity_flag` | `int32` | Binary indicators for public holidays and promotional activity |
| `precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level` | `float64` | Daily precipitation, mean temperature, mean humidity, and mean wind level |

## Training Set Characteristics

Verified in [notebooks/EDA.ipynb](notebooks/EDA.ipynb):

- Daily time series per `(store_id, product_id)` pair with paired 24-hour arrays.
- All 4,500,000 training rows have complete 24-element lists for both `hours_sale` and `hours_stock_status`.
- No row-level nulls and no duplicate `(store_id, product_id, dt)` keys.
- `sale_amount` ranges from `0` to `44.9` (median `0.7`), with `4.46%` zero-sales days.
- `44.27%` of training rows experience at least one stockout hour between 06:00 and 21:59.

## Reading Example

If `hours_sale[14] = 0` and `hours_stock_status[14] = 1`, the item sold 0 units and was out of stock during 14:00-14:59. If that was the only stockout hour between 06:00 and 21:59, `stock_hour6_22_cnt` equals `1`.

Because recorded sales can understate demand during stockout hours, this project uses the hourly stock status to estimate lost sales before training next-day demand forecasts.

## Raw Files

| File | Date Range | Rows |
| --- | --- | ---: |
| `data/raw/data/train.parquet` | 2024-03-28 to 2024-06-25 | 4,500,000 |
| `data/raw/data/eval.parquet` | 2024-06-26 to 2024-07-02 | 350,000 |

## Processed Files

[Scripts/prepare.py](Scripts/prepare.py) combines both raw splits into `data/processed/` and adds a `split` column (`train` or `eval`). Types below use Polars names.

| File | Grain | Rows |
| --- | --- | ---: |
| `data/processed/daily.parquet` | store x product x day | 4,850,000 |
| `data/processed/hourly.parquet` | store x product x day x hour | 116,400,000 |

### `daily.parquet`

Key: `(store_id, product_id, dt)`. Keeps all daily raw columns except `hours_sale` and `hours_stock_status` (moved to `hourly.parquet`).

| Added / Updated Column | Type | Meaning |
| --- | --- | --- |
| `dt` | `Date` | Parsed date from raw string |
| `split` | `String` | Source split (`train` or `eval`) |
| `has_24_hours` | `Boolean` | Both hourly lists have length 24 |
| `has_known_hourly_sales` | `Boolean` | All 24 hourly sales values are finite numbers |
| `has_known_hourly_stock` | `Boolean` | All 24 hourly stock flags are `0` or `1` |
| `hourly_sales_match_daily` | `Boolean` | Sum of hourly sales is within `1e-6` of `sale_amount` |
| `hourly_stock_matches_daily` | `Boolean` | Sum of 06:00-21:59 stock flags equals `stock_hour6_22_cnt` |
| `is_complete_day` | `Boolean` | Passes all five quality checks above |

### `hourly.parquet`

Key: `(store_id, product_id, dt, hour)`. Explodes every day with 24-hour arrays so sales and stock status stay aligned by hour. Filter on `is_complete_day == true` to ensure full quality checks pass.

| Column | Type | Meaning |
| --- | --- | --- |
| `store_id`, `product_id` | `Int64` | Store and product IDs |
| `dt` | `Date` | Sale date |
| `split` | `String` | Source split (`train` or `eval`) |
| `third_category_id` | `Int64` | Level-3 category ID |
| `is_complete_day` | `Boolean` | Daily quality flag carried from `daily.parquet` |
| `hourly_sales` | `Float64` | Recorded sales for the hour (from `hours_sale`) |
| `stock_status` | `Int64` | Stock flag from `hours_stock_status` (`1` = stockout, `0` = in stock) |
| `hour` | `UInt8` | Hour of day `0`-`23` (e.g., `14` = 14:00-14:59) |
| `is_stockout` | `Boolean` | `true` if out of stock, `false` if in stock, `null` if missing/invalid |

Demand recovery reads `hourly.parquet` filtered to `hour` 6-21 and `is_complete_day = true`. Hours outside 06:00-21:59 are unmonitored and excluded from stockout recovery.

Source: [FreshRetailNet-50K on Hugging Face](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) | [EDA Notebook](notebooks/EDA.ipynb)
