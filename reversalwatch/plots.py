"""Six straightforward research figures, generated from saved experiment tables."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, confusion_matrix
from .data import ROOT
from .models import NAMES

plt.rcParams.update({'figure.dpi': 120, 'savefig.dpi': 155, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
COLORS = {'logistic_regression': '#2366a4', 'random_forest': '#c46b2c'}


def finish(fig, root: Path, stem: str, caption: str, manifest: list):
    folder = root / 'outputs' / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'{stem}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(folder / f'{stem}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    manifest.append({'figure': stem, 'caption': caption, 'files': f'{stem}.png, {stem}.pdf'})


def run_figures(root: Path = ROOT) -> pd.DataFrame:
    tables = root / 'outputs' / 'tables'
    metrics = pd.read_csv(tables / 'exp1_model_metrics.csv')
    predictions = pd.read_csv(tables / 'exp1_test_predictions.csv')
    feature_comparison = pd.read_csv(tables / 'exp2_feature_comparison.csv')
    manifest = []

    # Figure 1: model AP and event-rate baseline for both reversal directions.
    test = metrics.loc[metrics.split.eq('test')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, direction in zip(axes, ('up', 'down')):
        frame = test.loc[test.direction.eq(direction)].set_index('model')
        bars = ax.bar([0, 1], [frame.loc[m, 'average_precision'] for m in NAMES],
                      color=[COLORS[m] for m in NAMES], width=.58)
        ax.axhline(float(frame.event_rate.iloc[0]), color='#888', ls='--', label='Event-rate baseline')
        ax.set(xticks=[0, 1], xticklabels=['Logistic\nRegression', 'Random\nForest'],
               title=direction.title() + ' reversals', ylabel='Test average precision', ylim=(0, 1))
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .02,
                    f'{bar.get_height():.3f}', ha='center', fontsize=9)
        ax.legend(fontsize=8)
    fig.suptitle('Experiment 1 — 30-day reversal prediction')
    finish(fig, root, 'exp1_model_comparison', 'Held-out average precision and observed event rates.', manifest)

    # Figures 2-5: precision-recall curves and confusion matrices for each direction.
    for direction in ('up', 'down'):
        subset = predictions.loc[predictions.direction.eq(direction)]
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        baseline_drawn = False
        for model in NAMES:
            data = subset.loc[subset.model.eq(model)]
            precision, recall, _ = precision_recall_curve(data.actual, data.probability)
            ax.plot(recall, precision, color=COLORS[model], lw=2, label=model.replace('_', ' ').title())
            if not baseline_drawn:
                ax.axhline(data.actual.mean(), color='#888', ls='--', label='Event-rate baseline')
                baseline_drawn = True
        ax.set(title=f'Experiment 1 — {direction.title()} reversal: precision and recall',
               xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.2); ax.legend(fontsize=8)
        finish(fig, root, f'exp1_precision_recall_{direction}_30',
               f'Precision-recall curves for held-out {direction} reversals.', manifest)

        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, model in zip(axes, NAMES):
            data = subset.loc[subset.model.eq(model)]
            matrix = confusion_matrix(data.actual, data.prediction, labels=[0, 1])
            ax.imshow(matrix, cmap='Blues')
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, str(value), ha='center', va='center', fontsize=13)
            ax.set(xticks=[0, 1], xticklabels=['No', 'Yes'], yticks=[0, 1],
                   yticklabels=['No', 'Yes'], xlabel='Predicted reversal', ylabel='Actual reversal',
                   title=model.replace('_', ' ').title())
        fig.suptitle(f'Experiment 1 — {direction.title()} reversal: confusion matrices')
        finish(fig, root, f'exp1_confusion_{direction}_30',
               f'True and false predictions at validation-selected cutoffs, {direction} reversals.', manifest)

    # Figure 6: stock-only vs stock-and-market feature comparison.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, direction in zip(axes, ('up', 'down')):
        sub = feature_comparison.loc[feature_comparison.split.eq('test') &
                                     feature_comparison.direction.eq(direction)]
        x = np.arange(2)
        for i, model in enumerate(NAMES):
            values = [float(sub.loc[sub.model.eq(model) & sub.feature_set.eq(v),
                                    'average_precision'].iloc[0])
                      for v in ('stock_only', 'stock_and_market')]
            ax.bar(x + (i - .5)*.35, values, width=.34, color=COLORS[model],
                   label=model.replace('_', ' ').title())
        ax.set(title=direction.title() + ' reversals', xticks=x,
               xticklabels=['Stock only\n6 features', 'Stock + market\n10 features'],
               ylabel='Test average precision', ylim=(0, 1))
        ax.legend(fontsize=8)
    fig.suptitle('Experiment 2 — Do market indicators help?')
    finish(fig, root, 'exp2_feature_comparison',
           'Stock-only features compared with stock and market features, on matched dates.', manifest)

    output = tables / 'FIGURE_MANIFEST.csv'
    result = pd.DataFrame(manifest)
    result.to_csv(output, index=False)
    print(f'  Saved {len(result)} figures as {2*len(result)} PNG/PDF files', flush=True)
    return result
