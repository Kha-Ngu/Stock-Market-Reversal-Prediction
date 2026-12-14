"""Human-readable research overview generated from the real experiment CSVs."""
from pathlib import Path
import json
import pandas as pd
from .data import ROOT, FEATURES, TICKERS


def render_report(root:Path=ROOT):
    t=root/'outputs'/'tables'
    x=pd.read_csv(t/'exp1_model_metrics.csv')
    a=pd.read_csv(t/'exp2_ablation_pca.csv')
    g=pd.read_csv(t/'exp3_generalization_gaps.csv')
    top=pd.read_csv(t/'exp1_top_decile.csv')
    chosen=x.loc[(x.split=='test')&(x.horizon==30)].copy()
    lines=['# ReversalWatch — Computed Results', '',
           '**Automatically generated from the bundled CSV files; do not edit numbers by hand.**', '',
           '## Data and definition','',
           f'- {len(TICKERS)} technology stocks, {len(FEATURES)} market features.',
           '- Up: at least a 5% fall over the past 20 sessions followed by at least an 8% rise within the next H sessions.',
           '- Down: at least a 5% rise over the past 20 sessions followed by at least an 8% fall within the next H sessions.',
           '- Chronological split: train 2018–2022, validate 2023–2024, test 2025–2026; crossing label windows are purged.',
           '- Historical stock-date observations are not independent trading opportunities.','',
           '## Experiment 1: Supervised models (30-day horizon)','',
           '| Direction | Model | Test n | Events | AP | Event-rate baseline | F1 | Precision | Recall | FP |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in chosen.iterrows():
        lines.append(f'| {r.direction} | {r.model.replace("_"," ")} | {int(r.n)} | {int(r.events)} | {r.average_precision:.3f} | {r.event_rate:.3f} | {r.f1:.3f} | {r.precision:.3f} | {r.recall:.3f} | {int(r.fp)} |')
    lines += ['', 'The event-rate baseline is prevalence, not classification accuracy. AP is a ranking metric, not percentage correct.',
              '', '### Highest-ranked observations', '',
              '| Direction | Overall event rate | Highest 10% event rate | Highest 10% events / n |',
              '|---|---:|---:|---:|']
    for _,r in top.iterrows():lines.append(f'| {r.direction} | {r.all_rate:.1%} | {r.top_rate:.1%} | {int(r.top_events)} / {int(r.top_n)} |')
    lines += ['', 'These numbers describe repeated historical stock-date observations. Adjacent dates and stocks can share future outcomes.',
              '', '## Experiment 2: Public-data ablation and PCA', '',
              '| Direction | Model | Stock only AP | +SPY/QQQ AP | +VIX AP | PCA-5 AP |',
              '|---|---|---:|---:|---:|---:|']
    for d in ('up','down'):
        for m in ('logistic_regression','random_forest'):
            q=a.loc[(a.split=='test')&(a.direction==d)&(a.model==m)].set_index('variant')
            lines.append(f'| {d} | {m.replace("_"," ")} | {q.loc["stock_only","average_precision"]:.3f} | {q.loc["stock_plus_spy_qqq","average_precision"]:.3f} | {q.loc["stock_plus_spy_qqq_vix","average_precision"]:.3f} | {q.loc["pca_5_components","average_precision"]:.3f} |')
    lines+=['', 'All feature groups use identical dated eligible observations; only input columns differ.',
            'PCA is an unsupervised transformation; keeping high-variance components does not necessarily preserve the best reversal predictors.',
            'K-Means groups market feature vectors without using event labels, so cluster reversal rates are descriptive.',
            '', '## Experiment 3: Generalization', '',
            '| Direction | Model | Horizon | Train AP | Validation AP | Test AP | Train–validation gap |',
            '|---|---|---:|---:|---:|---:|---:|']
    for _,r in g.loc[g.horizon==30].iterrows():
        lines.append(f'| {r.direction} | {r.model.replace("_"," ")} | {int(r.horizon)} | {r.train:.3f} | {r.validation:.3f} | {r.test:.3f} | {r.train_val_ap_gap:.3f} |')
    lines += ['', 'A higher training score than validation score suggests possible overfitting, but prevalence differences, temporal change, and dependence between labeled dates also matter.',
              '', '## Important limitations', '',
              '- The ten stocks are deliberately selected; results may not generalize to other securities.',
              '- Direction-specific labels require a 5% prior trend. All reported rates condition on eligible observations.',
              '- Adjacent daily labels often overlap; simple observation counts are not independent events.',
              '- These public inputs do not identify real-time institutional positions, short interest, short squeezes, or profitable trades.',
              '- VIX captures options-implied S&P 500 volatility, not the volatility of each individual stock.',
              '- Nonstationarity, market-regime changes, and choice of 5%/8% labeling thresholds remain research limitations.',
              '- Model and cutoff selection must never use the test period. No test-set tuning was performed.',
              '', '## What to cite and reproduce', '',
              'See `docs/PAPER_GUIDE.md`, `docs/DATA_SOURCES.md`, `docs/METHODOLOGY.md`, and `outputs/tables/FIGURE_MANIFEST.csv`.', '']
    out=root/'outputs'/'reports';out.mkdir(parents=True,exist_ok=True)
    path=out/'RESULTS_SUMMARY.md';path.write_text('\n'.join(lines),encoding='utf8')
    print(f'  Wrote {path.relative_to(root)}',flush=True)
    return path
