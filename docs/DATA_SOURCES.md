# Dataset inventory

## Files required to reproduce the classifiers (bundled)

| Source | Files | Treatment | Role |
|---|---|---|---|
| User-supplied daily stock histories (Yahoo-style OHLCV) | `data/raw/stocks/{NVDA,AMD,AVGO,MSFT,GOOG,AMZN,META,AAPL,TSLA,INTC}.csv` | Prices are adjusted closing prices; daily volume, 2018-01-02 to 2026-11-06 | Train and label the models |
| User-supplied exchange-traded-fund histories | `data/raw/benchmarks/SPY.csv`, `QQQ.csv` | Adjusted closes aligned to stock trading dates | Public market momentum indicators |
| Extra reference ETF | `data/raw/benchmarks/DIA.csv` | Preserved, not used in predictors | Supplementary data |
| FRED CBOE Volatility Index | `data/raw/market/VIXCLS.csv` | Most recent earlier value carried forward; source ends 2026-11-05 | Implied S&P 500 volatility predictor |

The VIX describes options-implied expected 30-calendar-day S&P 500 volatility. It is not an individual stock's realized volatility. The market CSV loader uses adjusted stock closing prices (dividend/split-adjusted) consistently for momentum and reversal labels.

## Supplementary historical data

- `data/raw/supplementary/F-F_Momentum_Factor_daily.csv`
- `data/raw/supplementary/F-F_ST_Reversal_Factor_daily.csv`
- `data/raw/supplementary/F-F_LT_Reversal_Factor_Daily.csv`

Data Library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
VIX source: https://fred.stlouisfed.org/series/VIXCLS

## SEC 13F / FINRA files

- SEC Form 13F reports long holdings with reporting delays and can include amendments. It does *not* disclose a fund's complete current short exposure or real-time crowding.
- FINRA daily short-sale volume is not outstanding short interest.

## Integrity/reproducibility

- `data/processed/data_manifest.json` contains SHA-256 checksums for required original input CSVs.
- `python run.py data` reconstructs 22,250 stock-day rows. Initial rolling-window rows may lack engineered features and are imputed with training-only medians during modeling.
- `data/processed/panel.csv` is generated. The raw source files remain unchanged.
- Date ranges and sample sizes are enforced in `tests/test_data.py`.
- `python run.py verify --full` rebuilds every result from these raw files and checks every output.
