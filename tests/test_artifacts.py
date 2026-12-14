from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from joblib import load
from reversalwatch.data import TICKERS, FEATURES, HORIZONS
from reversalwatch.models import NAMES

@pytest.mark.parametrize('direction',['up','down'])
@pytest.mark.parametrize('horizon',HORIZONS)
@pytest.mark.parametrize('name',NAMES)
def test_every_saved_model_is_loadable_and_predicts(root,panel,name,direction,horizon):
    path=root/'artifacts'/'models'/f'{name}_{direction}_{horizon}.joblib'
    assert path.exists(),f'Run python run.py all first: {path}'
    obj=load(path)
    sub=panel.loc[(panel.direction==direction)&panel[f'label_{horizon}'].notna()].tail(5)
    assert len(sub)==5
    values=obj.predict_proba(sub[list(FEATURES)])
    assert values.shape==(5,2)
    assert np.isfinite(values).all()
    assert ((values>=0)&(values<=1)).all()

@pytest.mark.parametrize('horizon',HORIZONS)
@pytest.mark.parametrize('direction',['up','down'])
def test_test_prediction_counts_match_summary(predictions,metrics,horizon,direction):
    for name in NAMES:
        s=predictions.loc[(predictions.horizon==horizon)&(predictions.direction==direction)&(predictions.model==name)]
        row=metrics.loc[(metrics.horizon==horizon)&(metrics.direction==direction)&(metrics.model==name)&(metrics.split=='test')].iloc[0]
        assert len(s)==row.n
        assert s.actual.sum()==row.events
        assert int(((s.prediction==1)&(s.actual==0)).sum())==row.fp
        assert s.probability.between(0,1).all()


def test_all_metrics_exist(metrics):
    assert len(metrics)==48
    assert set(metrics.split)=={'train','validation','test'}
    assert set(metrics.model)==set(NAMES)
    assert set(metrics.direction)=={'up','down'}
    assert set(metrics.horizon)==set(HORIZONS)
    assert (metrics.tp+metrics.fp+metrics.fn+metrics.tn==metrics.n).all()


def test_source_hashes_match_manifest(root):
    import hashlib
    data=json.loads((root/'data'/'processed'/'data_manifest.json').read_text())
    assert data['rows']==22250
    assert len(data['features'])==10
    assert len(data['inputs'])==14  # 10 stock + three ETFs + one VIX source
    for f in data['inputs']:
        p=root/f['path'];assert p.exists()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256']


def test_all_research_figures_have_both_formats(root):
    manifest=pd.read_csv(root/'outputs'/'tables'/'FIGURE_MANIFEST.csv')
    assert len(manifest)>=15
    for stem in manifest.figure:
        for extension in ['.png','.pdf']:
            p=root/'outputs'/'figures'/(str(stem)+extension)
            assert p.exists() and p.stat().st_size>2000
            with p.open('rb') as f:
                start=f.read(8)
            assert start.startswith(b'\x89PNG') if extension=='.png' else start.startswith(b'%PDF')


def test_reports_contain_experimental_results(root):
    summary=(root/'outputs'/'reports'/'RESULTS_SUMMARY.md').read_text()
    for header in ['Experiment 1','Experiment 2','Experiment 3','Logistic','Random','PCA']:
        assert header.lower() in summary.lower()
