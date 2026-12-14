# ReversalWatch — Computed Results

*Automatically generated from experiment tables. Rebuild with `run.py figures` or `run.py verify --full`.*

## Study

- Ten technology stocks; 30-trading-day predictions after a qualifying 5% prior 20-day trend.
- An event is an 8% or greater move against that trend within 30 sessions.
- Training: 2018–2022; validation: 2023–2024; held-out test: 2025–2026.
- Models: Logistic Regression and Random Forest. Both directions are evaluated separately.

## Experiment 1 — Comparing models

| Direction | Model | Events / Test n | Average precision | Event-rate baseline | F1 | Precision | Recall | False positives |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Up | Logistic Regression | 627 / 1133 | 0.763 | 0.553 | 0.710 | 0.554 | 0.989 | 499 |
| Up | Random Forest | 627 / 1133 | 0.734 | 0.553 | 0.713 | 0.553 | 1.000 | 506 |
| Down | Logistic Regression | 628 / 1611 | 0.523 | 0.390 | 0.574 | 0.485 | 0.704 | 470 |
| Down | Random Forest | 628 / 1611 | 0.515 | 0.390 | 0.558 | 0.393 | 0.963 | 934 |

Average precision (AP) describes how well predictions rank actual reversals, not the percent correct. The baseline is the fraction of eligible observations that reversed. False positives are incorrect warnings.

## Experiment 2 — Stock versus broader market inputs

| Direction | Model | Stock-only AP | Stock + market AP |
|---|---|---:|---:|
| Up | Logistic Regression | 0.741 | 0.763 |
| Up | Random Forest | 0.708 | 0.734 |
| Down | Logistic Regression | 0.500 | 0.523 |
| Down | Random Forest | 0.507 | 0.515 |

Stock-only uses six stock price/volume features. Stock + market uses those six plus SPY, QQQ and VIX indicators. Both use the same dated observations.

## Reproducing the results

From the project folder, run `.venv/bin/python run.py verify --full` on Linux/macOS, or `& .\.venv\Scripts\python.exe run.py verify --full` in Windows PowerShell.

Full metric tables: `outputs/tables/`. Figures: `outputs/figures/`.
These historical, overlapping stock-date observations do not represent independent trades or trading profits.
