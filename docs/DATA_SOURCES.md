# Included datasets

All CSV files are included in `data/raw/` and can be used offline. The project does not fetch live prices or call an API. The stock and SPY price files are user-supplied, Yahoo-style OHLCV datasets; their precise download provenance is not independently established here.

| Data | Location | Role in simplified project |
|---|---|---|
| Ten stock histories | `data/raw/stocks/*.csv` | Adjusted close and volume for the six features and reversal labels |
| SPY price history | `data/raw/benchmarks/SPY.csv` | Broad-market 20-day return feature |
| VIX series | `data/raw/market/VIXCLS.csv` | Volatility index feature; from [FRED](https://fred.stlouisfed.org/series/VIXCLS) |

Unused QQQ and DIA histories and academic supplementary factor CSVs from the earlier version have been excluded to simplify the submission.

## Preparation

- Each stock's history is sorted by date and uses **adjusted closing prices** (`Adj Close`).
- Daily return features use [pandas `pct_change`](https://pandas.pydata.org/docs/reference/api/pandas.Series.pct_change.html).
- The rolling-volume average uses the **previous 20 days**, not the day being predicted.
- Missing VIX observations are filled using the latest earlier available value, not a future observation.
- Forward prices are only used to calculate the target label, never as prediction inputs.
- For the train/test boundary (January 1, 2025), training observations whose label windows extend into the test period are excluded.

`python run.py data` recreates `data/processed/panel.csv` and `data_manifest.json`. There are **22,250 unfiltered stock-date rows**; the numbers eligible for a given reversal direction are smaller. The manifest is a short description, not a checksum system.
