# ReversalWatch — Computed Results

*Automatically generated from the project's experiment CSVs. Do not edit the figures manually.*

## Study overview

- **Data:** 10 technology stocks, 10 market features.
- **Reversal:** A stock moves at least 5% in the previous 20 trading days, then moves at least 8% in the opposite direction within the forecast window.
- **Time split:** Training 2018–2022; validation 2023–2024; held-out testing 2025–2026. Forward-label windows crossing split boundaries are excluded.
- **Results below:** 30-trading-day forecasts. Other horizons (10, 20, 60 days) are available in the CSV tables.

## Experiment 1 — Predicting reversals

| Direction | Model | Events / Test n | AP | Baseline | F1 | Precision | Recall | False positives |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Up | Logistic Regression | 627 / 1133 | 0.763 | 0.553 | 0.710 | 0.554 | 0.989 | 499 |
| Up | Random Forest | 627 / 1133 | 0.734 | 0.553 | 0.713 | 0.553 | 1.000 | 506 |
| Down | Logistic Regression | 628 / 1611 | 0.523 | 0.390 | 0.574 | 0.485 | 0.704 | 470 |
| Down | Random Forest | 628 / 1611 | 0.515 | 0.390 | 0.558 | 0.393 | 0.963 | 934 |

**Reading the table:** AP measures how well the model *ranks* reversal events; it is not the percentage of correct predictions. Baseline is the observed event rate. Precision describes how often a reversal warning was correct; recall describes how many actual reversals were detected. False positives are incorrect warnings.

## Experiment 2 — Effect of input features

| Direction | Model | Stock only AP | + SPY/QQQ AP | + VIX AP | PCA (5 components) AP |
|---|---|---:|---:|---:|---:|
| Up | Logistic Regression | 0.741 | 0.731 | 0.763 | 0.703 |
| Up | Random Forest | 0.708 | 0.717 | 0.734 | 0.670 |
| Down | Logistic Regression | 0.500 | 0.520 | 0.523 | 0.522 |
| Down | Random Forest | 0.507 | 0.542 | 0.515 | 0.500 |

**Reading the table:** The first three columns add broader market data to stock-only features. PCA compresses ten features into five components. Higher AP is better, but adding features or applying PCA does not guarantee an improvement. K-Means results are descriptive, not supervised reversal predictions.

## Experiment 3 — Generalization across time

| Direction | Model | Train AP | Validation AP | Test AP | Train–validation gap |
|---|---|---:|---:|---:|---:|
| Down | Logistic Regression | 0.489 | 0.391 | 0.523 | 0.098 |
| Up | Logistic Regression | 0.728 | 0.799 | 0.763 | -0.071 |
| Down | Random Forest | 0.798 | 0.350 | 0.515 | 0.448 |
| Up | Random Forest | 0.895 | 0.755 | 0.734 | 0.140 |

**Reading the table:** A large positive train–validation gap may indicate overfitting, although changes in market conditions and event rates also affect AP. The test period was not used to select models or thresholds.

## Reproduce and inspect

From the project directory, after completing setup:

```bash
.venv/bin/python run.py verify --full
```

On Windows PowerShell, run `& .\.venv\Scripts\python.exe run.py verify --full` instead.

Full metrics: `outputs/tables/`. Charts: `outputs/figures/`. This file summarizes historical, overlapping stock-date observations—not independent trades or evidence of profitable trading.
