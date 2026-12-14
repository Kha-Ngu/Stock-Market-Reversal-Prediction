"""Automatically generate a short, reader-friendly summary from experiment CSVs."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from .data import ROOT


def render_report(root: Path = ROOT) -> Path:
    tables = root / 'outputs' / 'tables'
    metrics = pd.read_csv(tables / 'exp1_model_metrics.csv')
    ablation = pd.read_csv(tables / 'exp2_feature_comparison.csv')
    test = metrics.loc[metrics.split.eq('test')]
    lines = [
        '# ReversalWatch — Computed Results', '',
        '*Automatically generated from experiment tables. Rebuild with `run.py figures` or `run.py verify --full`.*',
        '', '## Study', '',
        '- Ten technology stocks; 30-trading-day predictions after a qualifying 5% prior 20-day trend.',
        '- An event is an 8% or greater move against that trend within 30 sessions.',
        '- Training: 2018–2022; validation: 2023–2024; held-out test: 2025–2026.',
        '- Models: Logistic Regression and Random Forest. Both directions are evaluated separately.',
        '', '## Experiment 1 — Comparing models', '',
        '| Direction | Model | Events / Test n | Average precision | Event-rate baseline | F1 | Precision | Recall | False positives |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for _, row in test.iterrows():
        lines.append(f'| {row.direction.title()} | {row.model.replace("_", " ").title()} | '
                     f'{int(row.events)} / {int(row.n)} | {row.average_precision:.3f} | '
                     f'{row.event_rate:.3f} | {row.f1:.3f} | {row.precision:.3f} | '
                     f'{row.recall:.3f} | {int(row.fp)} |')
    lines += ['', 'Average precision (AP) describes how well predictions rank actual reversals, not the percent correct. '
              'The baseline is the fraction of eligible observations that reversed. False positives are incorrect warnings.',
              '', '## Experiment 2 — Stock versus broader market inputs', '',
              '| Direction | Model | Stock-only AP | Stock + market AP |',
              '|---|---|---:|---:|']
    for direction in ('up', 'down'):
        for model in ('logistic_regression', 'random_forest'):
            s = ablation.loc[(ablation.split == 'test') & (ablation.direction == direction) &
                             (ablation.model == model)].set_index('feature_set')
            lines.append(f'| {direction.title()} | {model.replace("_", " ").title()} | '
                         f'{s.loc["stock_only", "average_precision"]:.3f} | '
                         f'{s.loc["stock_and_market", "average_precision"]:.3f} |')
    lines += ['', 'Stock-only uses six stock price/volume features. Stock + market uses those six '
              'plus SPY, QQQ and VIX indicators. Both use the same dated observations.',
              '', '## Reproducing the results', '',
              'From the project folder, run `.venv/bin/python run.py verify --full` on Linux/macOS, '
              r'or `& .\.venv\Scripts\python.exe run.py verify --full` in Windows PowerShell.',
              '', 'Full metric tables: `outputs/tables/`. Figures: `outputs/figures/`.',
              'These historical, overlapping stock-date observations do not represent independent trades or trading profits.', '']
    folder = root / 'outputs' / 'reports'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'RESULTS_SUMMARY.md'
    path.write_text('\n'.join(lines), encoding='utf8')
    print(f'  Wrote {path.relative_to(root)}', flush=True)
    return path
