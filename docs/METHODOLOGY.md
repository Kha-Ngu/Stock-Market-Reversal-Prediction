# Methodology and equations

This code is for transparent research, not live trading recommendations.

## Prediction task

Observation = one **stock × trading date**. For each date, calculate adjusted-close return across the **preceding 20 stock sessions**. An initial return at or below −5% is eligible for an **upward reversal**; an initial return at or above +5% is eligible for a **downward reversal**. Neither class is assigned to neutral-trend observations. A target `y = 1` occurs if the adjusted closing price crosses **8% in the opposite direction relative to the prediction-day adjusted price** at any point within the next H sessions; H = 10, 20, 30, 60. The full future H-session window must exist for the target to be evaluated. The 5% and 8% cutoffs are author-selected research definitions, not universally accepted financial standards.

These labels are **not** the same as short squeezes, actual fund crowding, or profitable trade entries.

## Ten engineered predictors

1. `mom5 = adjusted_close[t] / adjusted_close[t-5] - 1`.
2. `mom20` uses 20 preceding sessions; defines the eligible direction but also remains a predictor.
3. `mom60` uses 60 preceding sessions.
4. `volume_ratio = volume[t] / mean(volume[t-20:t-1])` — the reference excludes the current observation.
5. `volatility20 = std(daily_adjusted_returns over previous 20 sessions)`.
6. `ma_gap20 = adjusted_close[t] / mean(adjusted_close[t-19:t]) - 1`.
7. `spy_mom20 = SPY_adjusted[t] / SPY_adjusted[t-20] - 1`.
8. `qqq_mom20 = QQQ_adjusted[t] / QQQ_adjusted[t-20] - 1`.
9. `vix = most recent VIX observed on or before t`.
10. `vix_change5 = vix[t] / vix[t-5] - 1`.

All predictive features use time t or earlier. No future prices are inputs. NaNs are imputed using training-period medians only. `data.py` contains the authoritative implementation.

## Three experiments

### Experiment 1 — Supervised model comparison

Two models: **logistic regression** (median imputation, standard scaling, class weights) and **random forest** (100 trees, max depth 8, minimum 20 rows/leaf, class weights). Both train separately by reversal direction and horizon, for **16 model-direction-horizon combinations**. Report training, validation and held-out test metrics for all 16: accuracy, precision, recall, F1, ROC AUC, average precision, Brier score, and TP/FP/TN/FN. A no-skill ranking reference has AP near reversal event prevalence, not near a universally fixed 0.5. Model probability scores are not guaranteed well calibrated.

### Experiment 2 — Public market data ablation, PCA, K-Means

Compare matched observations with 6 stock-only features, 8 features including SPY and QQQ, and 10 including VIX and its 5-day change. The **test sample is unchanged** across ablations. Fit PCA to 5 components after training-only imputation and scaling; compare AP against original features. PCA sees no label during dimensionality reduction. K-Means (k=3) groups standardized market observations without using event labels; its test-period cluster reversal rates are **descriptive**, not independent event predictions. A separate training-fitted 2D PCA is used for visualization. Compare K=2..5 using train-sample silhouette scores without selecting k based on test labels.

### Experiment 3 — Overfitting and generalization

Compare training, validation, and test AP for each model and horizon. Compare three random-forest complexities: constrained (depth 3, min leaf 70), moderate (depth 8, leaf 20), unconstrained (full depth, leaf 1). Diagnostic tests also break held-out results out by ticker and by year. Do not use test-year comparisons to tune model settings. These metrics can be affected by changing event prevalence and overlapping labels, so a train–validation difference is **evidence of potential overfitting, not proof of its cause**.

## Avoiding temporal leakage

- Train: dates **before 2023-01-01**; validation: **2023-01-01 to 2024-12-31**; test: **2025-01-01 onward**.
- Train rows whose future label endpoint crosses 2023-01-01 are **purged**. Validation rows crossing 2025-01-01 are purged.
- The label is computed using future prices but is **never a feature**.
- Median imputation, standardization, PCA, and K-Means are fitted only on pre-2023 observations. Test observations are only transformed using learned training parameters.
- Thresholds are chosen by highest validation F1 across 0.20,0.225,...0.80, never from test results. Threshold curves on the final test set are clearly labeled *diagnostic only*.
- All experiments fix `random_state=42`, are reproducible from the source CSVs, and do not fetch live information.

## Interpretation safeguards

These daily stock-date labels can overlap for many consecutive dates and for correlated stocks; 100 stock-date hits do **not** mean 100 independent profitable opportunities. No transaction costs, borrow costs, bid/ask spread, slippage, or investment performance are modeled. A high AP is not the fraction of forecasts that were correct, and a high recall can coexist with many false alerts. The ten selected stocks limit generalization. Comparisons between datasets with different reversal event rates must consider different baselines.
