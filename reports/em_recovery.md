# Exponential EM demand recovery

Run: python Scripts/recover.py --method em

Outputs: data/processed/em/recovered_YYYY-MM-DD.parquet

Each store-product-weekday-hour profile uses history strictly before the recovery week.
Hourly demand is assumed exponential. In-stock sales are observed demand. Stockout
sales are treated as right-censoring thresholds. The E-step replaces censored
demand with sales + current mean, and the M-step averages observed and expected
demand. Groups without any in-stock observations remain unscored. For an all-zero
profile, the fitted mean is the zero boundary limit.

This is an experimental model assumption. Hourly stock flags do not reveal exact
inventory censoring thresholds or replenishment within an hour. The exponential
distribution also does not explicitly model a point mass at zero. Fractional sales
are supported. A completely hidden simulated hour uses the unconditional mean,
without access to its held-out actual sales.

Evaluation uses the existing seasonal-naive protocol, the existing 200-pair
LightGBM cohort, and the 2,000-pair simulated-stockout notebook. LightGBM evaluation
uses observed lagged sales in daily forecasts. Compare methods on identical rows.
Positive improvement_pct means lower MAE than the corresponding baseline.

Reference for exponential right-censoring EM:
https://www.econstor.eu/bitstream/10419/22198/1/24_tk_gm_skn.pdf
