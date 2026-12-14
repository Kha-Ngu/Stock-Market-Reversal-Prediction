# Dataset inventory, provenance, and limitations

## Files required to reproduce the classifiers (bundled)

| Source | Files | Treatment | Role |
|---|---|---|---|
| User-supplied daily stock histories (Yahoo-style OHLCV) | `data/raw/stocks/{NVDA,AMD,AVGO,MSFT,GOOG,AMZN,META,AAPL,TSLA,INTC}.csv` | Prices are adjusted closing prices; daily volume, 2018-01-02 to 2026-11-06 | Train and label the models |
| User-supplied exchange-traded-fund histories | `data/raw/benchmarks/SPY.csv`, `QQQ.csv` | Adjusted closes aligned to stock trading dates | Public market momentum indicators |
| Extra reference ETF | `data/raw/benchmarks/DIA.csv` | Preserved, not used in predictors | Supplementary data |
| FRED CBOE Volatility Index | `data/raw/market/VIXCLS.csv` | Most recent earlier value carried forward; source ends 2026-11-05 | Implied S&P 500 volatility predictor |

The CSVs were supplied by the project author. Their original upstream download URLs and precise download dates were not embedded in the source files. **The user must verify rights to redistribute historical third-party price data before publicly publishing the repository.** The private, course-submission ZIP may have different permitted usage than public GitHub hosting. No online requests are made to run the project.

The VIX describes options-implied expected 30-calendar-day S&P 500 volatility. It is not an individual stock's realized volatility. The market CSV loader uses adjusted stock closing prices (dividend/split-adjusted) consistently for momentum and reversal labels.

## Supplementary historical data (bundled, not predictors)

- `data/raw/supplementary/F-F_Momentum_Factor_daily.csv`
- `data/raw/supplementary/F-F_ST_Reversal_Factor_daily.csv`
- `data/raw/supplementary/F-F_LT_Reversal_Factor_Daily.csv`

These are copies of user-supplied Kenneth R. French Data Library historical market-factor files. They are retained for related-work and optional descriptive research, **not** added to the ten predictive features. The historic factor values can be revised and might not have been published at each simulated prediction date; using them as contemporaneous predictors without timing controls could cause leakage.

Data Library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
VIX source: https://fred.stlouisfed.org/series/VIXCLS

## SEC 13F / FINRA files supplied but deliberately excluded from executable pipeline

The author also supplied 15 large SEC 13F ZIP archives spanning periods in 2023–2026 and a handful of FINRA daily short-sale files. They are **not included in the rebuilt submitted repository** because these files are large, not needed for the selected three experiments, and their timing and coverage are unsuitable as verified point-in-time positioning features. Original SEC archives exceed a gigabyte in total. They are retained separately in the author's original upload collection, not processed or silently represented by invented holdings.

- SEC Form 13F reports long holdings with reporting delays and can include amendments. It does *not* disclose a fund's complete current short exposure or real-time crowding.
- FINRA daily short-sale volume is not outstanding short interest.
- Consequently, model outputs **cannot** directly measure institutional crowded trades or detect hedge-fund positions.

## Integrity/reproducibility

- `data/processed/data_manifest.json` contains SHA-256 checksums for required original input CSVs.
- `python run.py data` reconstructs 22,250 stock-day rows. Initial rolling-window rows may lack engineered features and are imputed with training-only medians during modeling.
- `data/processed/panel.csv` is generated. The raw source files remain unchanged.
- Date ranges and sample sizes are enforced in `tests/test_data.py`.
- `python run.py verify --full` rebuilds every result from these raw files and checks every output.
