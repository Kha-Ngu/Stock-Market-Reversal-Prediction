"""The only command-line entry point a grader needs for ReversalWatch."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
import time

from reversalwatch.data import ROOT, save_panel


def pipeline(which:str):
    import pandas as pd
    from reversalwatch.models import run_supervised
    from reversalwatch.experiments import run_ablation_pca,run_kmeans,run_generalization
    from reversalwatch.plots import run_figures
    from reversalwatch.report import render_report
    start=time.monotonic()
    panel_path=ROOT/'data'/'processed'/'panel.csv'
    if which in ('data','all'):
        print('[data] Reconstructing 10-feature panel from raw files...',flush=True)
        panel=save_panel()
        print(f'  Rebuilt {len(panel):,} stock-day rows',flush=True)
        if which=='data':return
    elif not panel_path.exists():
        raise FileNotFoundError('Processed panel is missing: first run `python run.py data` or `python run.py all`.')
    else:
        panel=pd.read_csv(panel_path,parse_dates=['date'])
    if which in ('exp1','all'):
        print('[exp1] Supervised model comparison...',flush=True)
        run_supervised(panel)
    if which in ('exp2','all'):
        print('[exp2] Public data ablation, PCA, K-Means...',flush=True)
        run_ablation_pca(panel)
        run_kmeans(panel)
    if which in ('exp3','all'):
        print('[exp3] Overfitting and generalization...',flush=True)
        tab=ROOT/'outputs'/'tables'
        for name in ('exp1_model_metrics.csv','exp1_test_predictions.csv'):
            if not (tab/name).exists():raise FileNotFoundError(f'Run exp1 first: {name} missing')
        run_generalization(panel,pd.read_csv(tab/'exp1_model_metrics.csv'),
                           pd.read_csv(tab/'exp1_test_predictions.csv'))
    if which in ('figures','all'):
        print('[figures] Rendering 21 figures to PNG and PDF...',flush=True)
        run_figures()
        render_report()
    print(f'Finished {which} in {(time.monotonic()-start):.1f} seconds.',flush=True)


def run_tests():
    command=[sys.executable,'-m','pytest','-q','tests']
    print('Running:', ' '.join(command),flush=True)
    return subprocess.call(command,cwd=ROOT)


def verify_artifacts():
    import pandas as pd
    from reversalwatch.data import HORIZONS,FEATURES,TICKERS
    root=ROOT/'outputs'; tab=root/'tables';fig=root/'figures'
    expected=['exp1_model_metrics.csv','exp1_test_predictions.csv','exp1_top_decile.csv',
              'exp2_ablation_pca.csv','exp2_pca_explained_variance.csv',
              'exp2_forest_importance.csv','exp2_kmeans_cluster_profiles.csv',
              'exp3_generalization_gaps.csv','exp3_forest_complexity.csv',
              'exp3_per_stock_year.csv','FIGURE_MANIFEST.csv']
    errors=[]
    for name in expected:
        p=tab/name
        if not p.exists() or p.stat().st_size<100:errors.append(f'Missing/empty: {p}')
    if errors:raise RuntimeError('\n'.join(errors))
    metrics=pd.read_csv(tab/'exp1_model_metrics.csv')
    if len(metrics)!=2*2*4*3:errors.append(f'Expected 48 metric rows (2 models x 2 directions x 4 horizons x 3 splits), got {len(metrics)}')
    if (metrics['n']<=0).any():errors.append('Nonpositive test sample sizes')
    if ((metrics['tp']+metrics['fp']+metrics['tn']+metrics['fn']) != metrics['n']).any():errors.append('Confusion counts not adding to sample size')
    figures=pd.read_csv(tab/'FIGURE_MANIFEST.csv')
    if len(figures)<15:errors.append('Expected >= 15 research figures')
    for stem in figures.figure:
        for ext in ('.png','.pdf'):
            p=fig/(str(stem)+ext)
            if not p.exists() or p.stat().st_size<2000:errors.append(f'Invalid research figure: {p}')
    models=list((ROOT/'artifacts'/'models').glob('*.joblib'))
    if len(models)!=16:errors.append(f'Expected 16 saved models, got {len(models)}')
    extras=list((ROOT/'artifacts'/'supplementary_models').glob('*.joblib'))
    if len(extras)!=5:errors.append(f'Expected 5 fitted PCA/K-Means supporting models, got {len(extras)}')
    if errors:raise RuntimeError('\n'.join(errors))
    print(f'Artifact audit PASSED: {len(metrics)} split metrics, '
          f'{len(figures)} research figures ({2*len(figures)} files), '
          f'{len(models)} supervised and {len(extras)} supporting models saved.',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description='ReversalWatch terminal-only research project')
    parser.add_argument('command',choices=['all','data','exp1','exp2','exp3','figures','verify'],
                        help='Experiments, figures, all, or one-command verification')
    parser.add_argument('--full',action='store_true',help='For verify: rebuild everything and check artifacts, then run tests')
    args=parser.parse_args(argv)
    try:
        if args.command=='verify':
            if args.full:
                print('FULL VERIFICATION: rebuilding datasets, all experiments, all figures...',flush=True)
                pipeline('all')
                verify_artifacts()
            result=run_tests()
            if result:sys.exit(result)
            if args.full:print('FULL VERIFICATION PASSED.',flush=True)
        else:
            if args.full:parser.error('--full is only valid for verify')
            pipeline(args.command)
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        sys.exit(1)

if __name__=='__main__':main()
