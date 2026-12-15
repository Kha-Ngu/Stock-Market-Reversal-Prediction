"""Make six straightforward figures from the saved experiment CSV tables.

Sources:
1. https://matplotlib.org/stable/tutorials/pyplot.html
2. https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html
3. https://matplotlib.org/stable/gallery/subplots_axes_and_figures/subplots_demo.html
4. https://matplotlib.org/stable/gallery/lines_bars_and_markers/bar_labels.html
5. https://matplotlib.org/stable/gallery/subplots_axes_and_figures/subplots_adjust.html
6. https://matplotlib.org/stable/gallery/lines_bars_and_markers/plot_precision_recall.html
7. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html
8. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
9. https://numpy.org/doc/stable/reference/generated/numpy.ndenumerate.html
10. https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html
11. https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html#pandas.DataFrame.to_csv
"""

import matplotlib
matplotlib.use('Agg')  # Make figures on Linux servers without a display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, confusion_matrix

from .data import ROOT
from .models import MODEL_NAMES

COLORS = {'logistic_regression': '#2864a3', 'random_forest': '#c47a36'}
NICE_NAMES = {'logistic_regression': 'Logistic Regression', 'random_forest': 'Random Forest'}


def save_figure(fig, name, caption, manifest):
    """Save the same chart as a PNG and PDF, then close the plot."""
    out = ROOT / 'outputs' / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.png', dpi=150, bbox_inches='tight')
    fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    manifest.append({'figure': name, 'caption': caption})


def make_figures():
    """Make five model-comparison charts and one PCA-comparison chart."""
    out = ROOT / 'outputs' / 'tables'
    exp1 = pd.read_csv(out / 'exp1_model_metrics.csv')
    pred = pd.read_csv(out / 'exp1_test_predictions.csv')
    exp2 = pd.read_csv(out / 'exp2_pca_comparison.csv')
    manifest = []

    # Figure 1: compare two classifiers on held-out Average Precision (AP).
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, direction in zip(axes, ('up', 'down')):
        rows = exp1.loc[exp1.direction.eq(direction)].set_index('model')
        heights = [rows.loc[m, 'average_precision'] for m in MODEL_NAMES]
        bars = ax.bar(range(2), heights, color=[COLORS[m] for m in MODEL_NAMES])
        ax.axhline(rows.event_rate.iloc[0], linestyle='--', color='gray', label='Event rate')
        ax.set(xticks=range(2), xticklabels=['Logistic\nRegression', 'Random\nForest'],
               ylim=(0, 1), ylabel='Average precision', title=f'{direction.title()} reversals')
        ax.bar_label(bars, fmt='%.3f', padding=3)
        ax.legend(fontsize=8)
    fig.suptitle('Experiment 1: Which classifier performs better?')
    save_figure(fig, 'exp1_model_comparison', 'Test average precision by classifier and direction.', manifest)

    # Figures 2–5: precision-recall curve and confusion matrices for each direction.
    # Docs: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html
    for direction in ('up', 'down'):
        relevant = pred.loc[pred.direction.eq(direction)]
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for name in MODEL_NAMES:
            frame = relevant.loc[relevant.model.eq(name)]
            precision, recall, _ = precision_recall_curve(frame.actual, frame.probability)
            ax.plot(recall, precision, label=NICE_NAMES[name], color=COLORS[name], linewidth=2)
        ax.axhline(relevant.actual.mean(), linestyle='--', color='gray', label='Event rate')
        ax.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1),
               title=f'Experiment 1: {direction.title()} reversal precision–recall')
        ax.grid(alpha=.2)
        ax.legend()
        save_figure(fig, f'exp1_precision_recall_{direction}_30',
                    f'Precision–recall curves for {direction} reversals.', manifest)

        fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.8))
        for ax, name in zip(axes, MODEL_NAMES):
            frame = relevant.loc[relevant.model.eq(name)]
            matrix = confusion_matrix(frame.actual, frame.prediction, labels=[0, 1])
            ax.imshow(matrix, cmap='Blues')
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, str(value), ha='center', va='center', fontsize=12)
            ax.set(xticks=[0, 1], xticklabels=['No', 'Yes'],
                   yticks=[0, 1], yticklabels=['No', 'Yes'],
                   xlabel='Predicted reversal', ylabel='Actual reversal',
                   title=NICE_NAMES[name])
        fig.suptitle(f'Experiment 1: {direction.title()} reversal confusion matrices (threshold 0.5)')
        save_figure(fig, f'exp1_confusion_{direction}_30',
                    f'Test confusion matrices for {direction} reversals.', manifest)

    # Figure 6: does PCA help? Both variants use the same six original columns.
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, direction in zip(axes, ('up', 'down')):
        data = exp2.loc[exp2.direction.eq(direction)]
        x = np.arange(2)
        for i, name in enumerate(MODEL_NAMES):
            rows = data.loc[data.model.eq(name)].set_index('features')
            values = [rows.loc[f, 'average_precision'] for f in ('original_6', 'pca_3')]
            ax.bar(x + (i - .5) * .35, values, width=.34,
                   label=NICE_NAMES[name], color=COLORS[name])
        ax.set(xticks=x, xticklabels=['Original\n6 features', 'PCA\n3 components'],
               title=f'{direction.title()} reversals', ylim=(0, 1),
               ylabel='Average precision')
        ax.legend(fontsize=8)
    fig.suptitle('Experiment 2: Original features versus PCA')
    save_figure(fig, 'exp2_pca_comparison', 'Test AP with 6 original features versus 3 PCA components.', manifest)

    pd.DataFrame(manifest).to_csv(out / 'FIGURE_MANIFEST.csv', index=False)
    print(f'  Saved {len(manifest)} figures (6 PNG, 6 PDF).')
    write_summary(exp1, exp2)


def write_summary(exp1, exp2):
    """A short Markdown report; all numbers come directly from the CSV tables."""
    lines = [
        '# ReversalWatch — Results', '',
        'Automatically generated from the saved experiment results.', '',
        '## Project setup', '',
        '- Ten technology stocks; 2018–2024 training, 2025–2026 testing.',
        '- Six input features; upward and downward 30-trading-day reversal labels.',
        '- A reversal is an 8% opposite move after a qualifying 5% prior 20-day trend.',
        '- Both experiments use the same chronological split and a 0.5 cutoff.', '',
        '## Experiment 1 — Logistic Regression versus Random Forest', '',
        '| Direction | Model | AP | Precision | Recall | F1 | False positives | Test events / n |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for _, r in exp1.iterrows():
        lines.append(f'| {r.direction} | {NICE_NAMES[r.model]} | {r.average_precision:.3f} | '
                     f'{r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} | {int(r.fp)} | '
                     f'{int(r.events)} / {int(r.n)} |')
    lines.extend(['', 'AP measures ranking quality, not overall prediction accuracy.', '',
                  '## Experiment 2 — Original features versus PCA', '',
                  '| Direction | Model | Original 6 AP | PCA 3 AP | PCA variance retained |',
                  '|---|---|---:|---:|---:|'])
    for direction in ('up', 'down'):
        for name in MODEL_NAMES:
            sub = exp2.loc[exp2.direction.eq(direction) & exp2.model.eq(name)].set_index('features')
            original = sub.loc['original_6']
            pca = sub.loc['pca_3']
            lines.append(f'| {direction} | {NICE_NAMES[name]} | {original.average_precision:.3f} | '
                         f'{pca.average_precision:.3f} | {pca.pca_variance:.1%} |')
    lines.extend(['', 'PCA is unsupervised: retained feature variance is not the same as '
                  'retaining predictive information.',
                  'Many stock-date outcome windows overlap, so these rows are not independent trades.',
                  'These results do not measure trading profitability.', '',
                  '## Reproduce', '',
                  'Linux/macOS: `.venv/bin/python run.py verify --full`',
                  'Windows PowerShell: `& .\\.venv\\Scripts\\python.exe run.py verify --full`', ''])
    folder = ROOT / 'outputs' / 'reports'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'RESULTS_SUMMARY.md').write_text('\n'.join(lines), encoding='utf-8')
