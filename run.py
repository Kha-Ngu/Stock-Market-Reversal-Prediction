"""Command-line entry point for the ReversalWatch research project."""
from __future__ import annotations
import argparse
import subprocess
import sys
import time
import pandas as pd
from reversalwatch.data import ROOT, save_panel


def pipeline(which: str):
    from reversalwatch.models import run_supervised
    from reversalwatch.experiments import run_feature_comparison
    from reversalwatch.plots import run_figures
    from reversalwatch.report import render_report
    start = time.monotonic()
    panel_path = ROOT / 'data' / 'processed' / 'panel.csv'
    if which in ('data', 'all'):
        print('[data] Reconstructing the 30-day panel from raw files...', flush=True)
        panel = save_panel()
        print(f'  Rebuilt {len(panel):,} stock-day rows', flush=True)
        if which == 'data':
            return
    elif not panel_path.exists():
        raise FileNotFoundError('Processed panel missing; run `python run.py data` or `python run.py all`.')
    else:
        panel = pd.read_csv(panel_path, parse_dates=['date'])

    if which in ('exp1', 'all'):
        print('[exp1] Logistic Regression versus Random Forest, 30 days...', flush=True)
        run_supervised(panel)
    if which in ('exp2', 'all'):
        print('[exp2] Stock-only versus stock-and-market feature inputs...', flush=True)
        run_feature_comparison(panel)
    if which in ('figures', 'all'):
        print('[figures] Generating six figures and the summary...', flush=True)
        run_figures()
        render_report()
    print(f'Finished {which} in {(time.monotonic()-start):.1f} seconds.', flush=True)


def run_tests():
    command = [sys.executable, '-m', 'pytest', '-q', 'tests']
    print('Running:', ' '.join(command), flush=True)
    return subprocess.call(command, cwd=ROOT)


def verify_artifacts():
    from reversalwatch.data import FEATURES, HORIZONS
    tables = ROOT / 'outputs' / 'tables'
    figures = ROOT / 'outputs' / 'figures'
    errors = []
    expected = ('exp1_model_metrics.csv', 'exp1_test_predictions.csv',
                'exp2_feature_comparison.csv', 'FIGURE_MANIFEST.csv')
    for name in expected:
        path = tables / name
        if not path.exists() or path.stat().st_size < 100:
            errors.append(f'Missing/empty table: {path}')
    if errors:
        raise RuntimeError('\n'.join(errors))
    metrics = pd.read_csv(tables / 'exp1_model_metrics.csv')
    if len(metrics) != 12 or set(metrics.horizon) != {30}:
        errors.append(f'Expected 12 metric rows (2 models × 2 directions × 3 splits), got {len(metrics)}')
    if not (metrics.tp + metrics.fp + metrics.fn + metrics.tn == metrics.n).all():
        errors.append('Confusion matrix counts do not add up to sample size')
    exp2 = pd.read_csv(tables / 'exp2_feature_comparison.csv')
    if len(exp2) != 24 or set(exp2.feature_set) != {'stock_only', 'stock_and_market'}:
        errors.append('Expected 24 matched-feature comparison rows')
    manifest = pd.read_csv(tables / 'FIGURE_MANIFEST.csv')
    if len(manifest) != 6:
        errors.append(f'Expected 6 figures, got {len(manifest)}')
    for stem in manifest.figure:
        for ext in ('.png', '.pdf'):
            path = figures / (str(stem) + ext)
            if not path.exists() or path.stat().st_size < 2000:
                errors.append(f'Missing/invalid figure: {path}')
    saved = list((ROOT / 'artifacts' / 'models').glob('*.joblib'))
    if len(saved) != 4:
        errors.append(f'Expected 4 saved models, got {len(saved)}')
    if len(FEATURES) != 10 or HORIZONS != (30,):
        errors.append('Feature/horizon configuration is inconsistent')
    if not (ROOT / 'outputs' / 'reports' / 'RESULTS_SUMMARY.md').exists():
        errors.append('Results summary is missing')
    if errors:
        raise RuntimeError('\n'.join(errors))
    print(f'Artifact audit PASSED: {len(metrics)} model metrics, {len(exp2)} feature-comparison '
          f'metrics, {len(manifest)} figures ({len(manifest)*2} files), 4 saved models.', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='ReversalWatch: terminal-based stock reversal classification')
    parser.add_argument('command', choices=['all', 'data', 'exp1', 'exp2', 'figures', 'verify'],
                        help='Rebuild data, individual experiments, figures, or everything')
    parser.add_argument('--full', action='store_true',
                        help='For verify: rebuild data, experiments and figures before tests')
    args = parser.parse_args(argv)
    try:
        if args.command == 'verify':
            if args.full:
                print('FULL VERIFICATION: rebuilding dataset, both experiments and all figures...', flush=True)
                pipeline('all')
                verify_artifacts()
            result = run_tests()
            if result:
                sys.exit(result)
            if args.full:
                print('FULL VERIFICATION PASSED.', flush=True)
        else:
            if args.full:
                parser.error('--full is only valid for verify')
            pipeline(args.command)
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

if __name__ == '__main__':
    main()
