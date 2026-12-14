from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from reversalwatch.data import (ROOT,TICKERS,FEATURES,HORIZONS,load_prices,load_vix,
                                compute_features,forward_event_labels,split_task,
                                TRAIN_END,TEST_START)

@pytest.mark.parametrize('ticker',TICKERS)
def test_stock_files_have_expected_history(ticker):
    df=load_prices(ROOT/'data'/'raw'/'stocks'/f'{ticker}.csv')
    assert df.index.is_monotonic_increasing
    assert df.index.is_unique
    assert len(df)==2225
    assert df.index.min()==pd.Timestamp('2018-01-02')
    assert df.index.max()==pd.Timestamp('2026-11-06')
    assert (df['Adj Close']>0).all()

@pytest.mark.parametrize('ticker',['SPY','QQQ','DIA'])
def test_etf_files(ticker):
    df=load_prices(ROOT/'data'/'raw'/'benchmarks'/f'{ticker}.csv')
    assert len(df)>=2200 and df['Volume'].ge(0).all()

@pytest.mark.parametrize('broken',[
    'Date,Adj Close,Volume\n2020-01-01,1,1\n',
    'Date,Open,High,Low,Close,Adj Close,Volume\n2020-01-01,1,1,1,1,-10,1\n',
    'Date,Open,High,Low,Close,Adj Close,Volume\n2020-01-01,1,1,1,1,10,-1\n',
])
def test_invalid_price_files_raise(tmp_path,broken):
    f=tmp_path/'bad.csv';f.write_text(broken)
    with pytest.raises(ValueError):load_prices(f)

def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):load_prices(tmp_path/'missing.csv')

def test_vix_has_expected_values():
    s=load_vix(ROOT/'data'/'raw'/'market'/'VIXCLS.csv')
    assert s.loc['2018-01-02']==pytest.approx(9.77)
    assert s.index.is_monotonic_increasing
    assert s.notna().sum()>2000

def test_panel_schema_and_count(panel):
    assert panel.shape[0]==22250
    assert len(FEATURES)==10
    assert set(FEATURES).issubset(panel.columns)
    assert set(panel.Ticker)==set(TICKERS)
    assert not panel.duplicated(['Ticker','date']).any()
    assert panel.groupby('Ticker').size().eq(2225).all()
    assert panel['direction'].isin(['up','down','neutral']).all()

@pytest.mark.parametrize('horizon',HORIZONS)
def test_future_label_unavailable_on_last_dates(panel,horizon):
    for _,g in panel.groupby('Ticker'):
        assert g.sort_values('date').tail(horizon)[f'label_{horizon}'].isna().all()

def test_neutral_observations_not_labeled(panel):
    q=panel.loc[panel.direction.eq('neutral')]
    assert q[[f'label_{h}' for h in HORIZONS]].isna().all().all()

def test_momentum_calculation(panel):
    s=panel.loc[panel.Ticker=='AAPL'].sort_values('date').reset_index(drop=True)
    i=140
    assert s.loc[i,'mom20']==pytest.approx(s.loc[i,'adj_close']/s.loc[i-20,'adj_close']-1,rel=1e-8)

def test_volume_ratio_uses_previous_sessions(panel):
    from reversalwatch.data import load_prices
    d=load_prices(ROOT/'data'/'raw'/'stocks'/'NVDA.csv')
    sample=panel.loc[panel.Ticker=='NVDA'].sort_values('date').reset_index(drop=True)
    i=90
    expected=d['Volume'].iloc[i]/d['Volume'].iloc[i-20:i].mean()
    assert sample.loc[i,'volume_ratio']==pytest.approx(expected,rel=1e-10)

@pytest.mark.parametrize('feature',FEATURES)
def test_future_price_mutation_cannot_change_past_features(feature):
    from reversalwatch.data import load_prices,load_vix
    stock=load_prices(ROOT/'data'/'raw'/'stocks'/'NVDA.csv')
    spy=load_prices(ROOT/'data'/'raw'/'benchmarks'/'SPY.csv')['Adj Close']
    qqq=load_prices(ROOT/'data'/'raw'/'benchmarks'/'QQQ.csv')['Adj Close']
    vix=load_vix(ROOT/'data'/'raw'/'market'/'VIXCLS.csv')
    a=compute_features(stock,spy,qqq,vix)
    future=stock.copy();future.loc[future.index[121:],'Adj Close'] *= 100
    future.loc[future.index[121:],'Volume'] *= 100
    # Try altering future SPY/QQQ/VIX as well.
    spy2=spy.copy();spy2.iloc[121:]*=100
    qqq2=qqq.copy();qqq2.iloc[121:]*=100
    vix2=vix.copy();vix2.loc[vix2.index>stock.index[120]]*=100
    b=compute_features(future,spy2,qqq2,vix2)
    assert a.iloc[120][feature]==pytest.approx(b.iloc[120][feature],rel=1e-12)

@pytest.mark.parametrize('horizon',HORIZONS)
@pytest.mark.parametrize('direction',['up','down'])
def test_chronological_purged_splits(panel,direction,horizon):
    g=split_task(panel,direction,horizon)
    assert (g['train'].date<TRAIN_END).all()
    assert (pd.to_datetime(g['train'][f'label_end_{horizon}'])<TRAIN_END).all()
    assert g['validation'].date.ge(TRAIN_END).all()
    assert (pd.to_datetime(g['validation'][f'label_end_{horizon}'])<TEST_START).all()
    assert g['test'].date.ge(TEST_START).all()
    assert all(frame.direction.eq(direction).all() for frame in g.values())
    assert all(frame[f'label_{horizon}'].notna().all() for frame in g.values())
    ids=[set(zip(f.Ticker,f.date)) for f in g.values()]
    assert not (ids[0]&ids[1] or ids[1]&ids[2] or ids[0]&ids[2])

@pytest.mark.parametrize('dir,h,expected', [('up',5,1),('up',5,0),('down',5,1),('down',5,0)])
def test_reversal_label_boundaries(dir,h,expected):
    # Define a qualifying trend on date 20, followed by either 9% (event) or 6% (no event).
    p=np.ones(26)*100
    p[20]=94 if dir=='up' else 106
    p[21:]=p[20] * (1+(.09 if expected else .06)*(1 if dir=='up' else -1))
    s=pd.Series(p,index=pd.bdate_range('2020-01-01',periods=26))
    y=forward_event_labels(s,horizons=(h,))
    assert y.loc[s.index[20],'direction']==dir
    assert y.loc[s.index[20],f'label_{h}']==expected

def test_incomplete_future_and_neutral():
    p=pd.Series([100.0]*30,index=pd.bdate_range('2020-01-01',periods=30))
    y=forward_event_labels(p,horizons=(5,))
    assert y.label_5.isna().all()

def test_label_threshold_validation():
    p=pd.Series([100.0]*30,index=pd.bdate_range('2020-01-01',periods=30))
    with pytest.raises(ValueError):forward_event_labels(p,prior_threshold=-.01)
    with pytest.raises(ValueError):forward_event_labels(p,horizons=(0,))
