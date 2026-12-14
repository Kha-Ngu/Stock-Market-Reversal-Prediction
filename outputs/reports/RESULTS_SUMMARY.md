# ReversalWatch — Computed Results

**Automatically generated from the bundled CSV files; do not edit numbers by hand.**

## Data and definition

- 10 technology stocks, 10 market features.
- Up: at least a 5% fall over the past 20 sessions followed by at least an 8% rise within the next H sessions.
- Down: at least a 5% rise over the past 20 sessions followed by at least an 8% fall within the next H sessions.
- Chronological split: train 2018–2022, validate 2023–2024, test 2025–2026; crossing label windows are purged.
- Historical stock-date observations are not independent trading opportunities.

## Experiment 1: Supervised models (30-day horizon)

| Direction | Model | Test n | Events | AP | Event-rate baseline | F1 | Precision | Recall | FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| up | logistic regression | 1133 | 627 | 0.763 | 0.553 | 0.710 | 0.554 | 0.989 | 499 |
| up | random forest | 1133 | 627 | 0.734 | 0.553 | 0.713 | 0.553 | 1.000 | 506 |
| down | logistic regression | 1611 | 628 | 0.523 | 0.390 | 0.574 | 0.485 | 0.704 | 470 |
| down | random forest | 1611 | 628 | 0.515 | 0.390 | 0.558 | 0.393 | 0.963 | 934 |

The event-rate baseline is prevalence, not classification accuracy. AP is a ranking metric, not percentage correct.

### Highest-ranked observations

| Direction | Overall event rate | Highest 10% event rate | Highest 10% events / n |
|---|---:|---:|---:|
| up | 55.3% | 97.4% | 111 / 114 |
| down | 39.0% | 54.9% | 89 / 162 |

These numbers describe repeated historical stock-date observations. Adjacent dates and stocks can share future outcomes.

## Experiment 2: Public-data ablation and PCA

| Direction | Model | Stock only AP | +SPY/QQQ AP | +VIX AP | PCA-5 AP |
|---|---|---:|---:|---:|---:|
| up | logistic regression | 0.741 | 0.731 | 0.763 | 0.703 |
| up | random forest | 0.708 | 0.717 | 0.734 | 0.670 |
| down | logistic regression | 0.500 | 0.520 | 0.523 | 0.522 |
| down | random forest | 0.507 | 0.542 | 0.515 | 0.500 |

All feature groups use identical dated eligible observations; only input columns differ.
PCA is an unsupervised transformation; keeping high-variance components does not necessarily preserve the best reversal predictors.
K-Means groups market feature vectors without using event labels, so cluster reversal rates are descriptive.

## Experiment 3: Generalization

| Direction | Model | Horizon | Train AP | Validation AP | Test AP | Train–validation gap |
|---|---|---:|---:|---:|---:|---:|
| down | logistic regression | 30 | 0.489 | 0.391 | 0.523 | 0.098 |
| up | logistic regression | 30 | 0.728 | 0.799 | 0.763 | -0.071 |
| down | random forest | 30 | 0.798 | 0.350 | 0.515 | 0.448 |
| up | random forest | 30 | 0.895 | 0.755 | 0.734 | 0.140 |

A higher training score than validation score suggests possible overfitting, but prevalence differences, temporal change, and dependence between labeled dates also matter.

## Important limitations

- The ten stocks are deliberately selected; results may not generalize to other securities.
- Direction-specific labels require a 5% prior trend. All reported rates condition on eligible observations.
- Adjacent daily labels often overlap; simple observation counts are not independent events.
- These public inputs do not identify real-time institutional positions, short interest, short squeezes, or profitable trades.
- VIX captures options-implied S&P 500 volatility, not the volatility of each individual stock.
- Nonstationarity, market-regime changes, and choice of 5%/8% labeling thresholds remain research limitations.
- Model and cutoff selection must never use the test period. No test-set tuning was performed.

## What to cite and reproduce

See `docs/PAPER_GUIDE.md`, `docs/DATA_SOURCES.md`, `docs/METHODOLOGY.md`, and `outputs/tables/FIGURE_MANIFEST.csv`.
