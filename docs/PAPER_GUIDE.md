# Seven-to-ten-page ACM-style research paper guide

Use the ACM conference proceedings template (https://www.acm.org/publications/proceedings-template) and Zotero to handle references. This is a planning guide, **not** a prewritten final paper. Use the fresh numbers in `outputs/reports/RESULTS_SUMMARY.md`, never copy old presentation metrics without rechecking.

## Suggested title and main question

**Can Public Market Indicators Predict Short-Horizon Reversals in Technology Stocks? A Comparison of Supervised Models and Generalization Tests**

Question: Do historical returns, volume, market-index returns, and expected volatility contain enough information to rank conditional large reversal events, without proprietary fund-position data?

## ACM paper section structure

1. **Abstract (~150–200 words).** Problem, dataset, 5%/8% label, two classifiers, three experiments, quantitative conclusion, limitations.
2. **Introduction & Related Work (~1–1.5 pages).** Motivation: sharp selloffs, short-position rebound exposure, difficulty of observing institutional positioning; cite Jegadeesh & Titman 1993; Daniel & Moskowitz 2016; Gu, Kelly & Xiu 2020. Be explicit that this project does not observe actual crowding.
3. **Method (~1.5–2 pages).** 10 stocks (2018–2026), 10 derived inputs, 10/20/30/60 session windows, 5% prior trend + 8% opposite event, chronological splits, purging, model hyperparameters, metric definitions. Include a process diagram/pseudocode for making labels; figures `exp1_stock_history` and `exp2_feature_correlations` support motivation and features.
4. **Experiments and Results (~3–4 pages).** Exactly three experiments:
   - **Exp 1:** `exp1_ap_horizons`, `exp1_precision_recall_up_30`, `exp1_precision_recall_down_30`, confusion matrices. Quote baseline prevalence and test AP. Include false alarms and sample sizes, not only scores.
   - **Exp 2:** `exp2_feature_ablation`, `exp2_pca_performance`, `exp2_pca_variance`, `exp2_forest_importance`; optionally `exp2_kmeans_pca_scatter` and cluster rates in appendix. Explain why PCA variance retention need not improve reversal ranking. K-Means is supporting analysis, not a fourth prediction model.
   - **Exp 3:** `exp3_train_validation_test`, `exp3_forest_complexity`, `exp3_test_by_year`. Compare training vs validation gaps, describe tree complexity and likely overfitting. Be cautious about shift in event prevalence over time.
5. **Conclusion and Discussion (~0.75–1 page).** Summarize actual measured results. Limitations: overlapping labels, biased stock sample, false positives, unknown institutional exposures, transaction costs, choice of reversal thresholds, economic usefulness untested. Future work: robustness of alternative labels, other securities, broader periods, time-aware confidence bounds.
6. **References.** Use Zotero to add DOI-backed scholarly papers. Suggested imported BibTeX: `docs/REFERENCES.bib`. Data-source websites belong in methodology/data provenance, not as substitutes for scholarly related work.
7. **Appendix (optional).** Additional 10/20/60-day tables, confusion matrices, cluster profiles, setup screenshot(s), parameter tables, complete figure manifest.

## Every figure should have

- Clearly labeled axes and units, data period and model/horizon in caption.
- Caption **beneath** the figure; table captions **above** tables (per professor).
- One or two sentences explaining the key point and its limits.
- No claim of measured hedge-fund crowding or 96% trade profitability.

`outputs/tables/FIGURE_MANIFEST.csv` names all files and suggested captions. Select only the strongest, most distinct charts for the main paper to avoid redundancy.

## Worked method pseudocode

```text
for each ticker and trading date t:
    calculate the 10 features using dates <= t
    if prior_20d_return <= -0.05: direction = upward
    elif prior_20d_return >= +0.05: direction = downward
    else: omit this observation from directional prediction
    for H in [10,20,30,60]:
        if any of t+1 ... t+H are missing: no label
        else label = 1 if adjusted close crosses 8% opposite direction
split by DATE; purge labels whose lookahead overlaps a later split
fit preprocessing and model on training only
choose decision cutoff on validation only
evaluate on 2025–2026 test labels without retuning
```

## What constitutes a scientific contribution?

The **research design and controlled public-data ablation** are the contribution, not a newly invented algorithm. The major finding should be grounded in recomputed AP, false-warning and generalization metrics (see generated summary), with comparisons to baseline prevalence and related literature without implying identical datasets or outcome definitions.
