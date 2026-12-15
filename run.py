"""Run ReversalWatch from the project folder; see README.md for commands."""
import argparse
import subprocess
import sys

import pandas as pd

from reversalwatch.data import ROOT, save_panel
from reversalwatch.models import run_experiment1, run_experiment2
from reversalwatch.plots import make_figures


def run(command):
    """Run only the requested stage, or all stages in order."""
    if command in ('data', 'all'):
        panel = save_panel()
        print(f'[data] Built {len(panel):,} stock-day observations.')
    else:
        panel_path = ROOT / 'data' / 'processed' / 'panel.csv'
        if not panel_path.exists():
            raise FileNotFoundError('Run `python run.py data` first.')
        panel = pd.read_csv(panel_path, parse_dates=['date', 'label_end_30'])

    if command in ('exp1', 'all'):
        print('[exp1] Logistic Regression versus Random Forest')
        run_experiment1(panel)
    if command in ('exp2', 'all'):
        print('[exp2] Six original features versus three PCA components')
        run_experiment2(panel)
    if command in ('figures', 'all'):
        print('[figures] Creating six PNG/PDF figures and the results summary')
        make_figures()


def check_outputs():
    """Quick check of the files needed for the course submission."""
    tables = ROOT / 'outputs' / 'tables'
    figs = ROOT / 'outputs' / 'figures'
    assert len(pd.read_csv(tables / 'exp1_model_metrics.csv')) == 4
    assert len(pd.read_csv(tables / 'exp2_pca_comparison.csv')) == 8
    assert len(list((ROOT / 'artifacts' / 'models').glob('*.joblib'))) == 4
    manifest = pd.read_csv(tables / 'FIGURE_MANIFEST.csv')
    assert len(manifest) == 6
    for stem in manifest['figure']:
        assert (figs / (stem + '.png')).exists()
        assert (figs / (stem + '.pdf')).exists()
    assert (ROOT / 'outputs' / 'reports' / 'RESULTS_SUMMARY.md').exists()
    print('Artifact audit PASSED: 4 saved models, 6 figures (PNG and PDF), 2 experiment tables.')


def main():
    parser = argparse.ArgumentParser(description='ReversalWatch undergraduate ML project')
    parser.add_argument('command', choices=['data', 'exp1', 'exp2', 'figures', 'all', 'verify'])
    parser.add_argument('--full', action='store_true', help='Rebuild everything before running tests')
    args = parser.parse_args()
    if args.command == 'verify':
        if args.full:
            run('all')
            check_outputs()
        # Test through the same Python interpreter used for setup.
        result = subprocess.call([sys.executable, '-m', 'pytest', '-q', 'tests'], cwd=ROOT)
        if result:
            sys.exit(result)
        if args.full:
            print('FULL VERIFICATION PASSED.')
    else:
        if args.full:
            parser.error('--full only works with verify')
        run(args.command)


if __name__ == '__main__':
    main()
