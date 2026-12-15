# ReversalWatch — Results

Automatically generated from the saved experiment results.

## Project setup

- Ten technology stocks; 2018–2024 training, 2025–2026 testing.
- Six input features; upward and downward 30-trading-day reversal labels.
- A reversal is an 8% opposite move after a qualifying 5% prior 20-day trend.
- Both experiments use the same chronological split and a 0.5 cutoff.

## Experiment 1 — Logistic Regression versus Random Forest

| Direction | Model | AP | Precision | Recall | F1 | False positives | Test events / n |
|---|---|---:|---:|---:|---:|---:|---:|
| up | Logistic Regression | 0.753 | 0.726 | 0.448 | 0.554 | 106 | 627 / 1133 |
| up | Random Forest | 0.698 | 0.581 | 0.772 | 0.663 | 349 | 627 / 1133 |
| down | Logistic Regression | 0.553 | 0.506 | 0.713 | 0.592 | 437 | 628 / 1611 |
| down | Random Forest | 0.492 | 0.560 | 0.268 | 0.362 | 132 | 628 / 1611 |

AP measures ranking quality, not overall prediction accuracy.

## Experiment 2 — Original features versus PCA

| Direction | Model | Original 6 AP | PCA 3 AP | PCA variance retained |
|---|---|---:|---:|---:|
| up | Logistic Regression | 0.753 | 0.730 | 79.9% |
| up | Random Forest | 0.698 | 0.662 | 79.9% |
| down | Logistic Regression | 0.553 | 0.530 | 71.2% |
| down | Random Forest | 0.492 | 0.509 | 71.2% |

PCA is unsupervised: retained feature variance is not the same as retaining predictive information.
Many stock-date outcome windows overlap, so these rows are not independent trades.
These results do not measure trading profitability.

## Reproduce

Linux/macOS: `.venv/bin/python run.py verify --full`
Windows PowerShell: `& .\.venv\Scripts\python.exe run.py verify --full`
