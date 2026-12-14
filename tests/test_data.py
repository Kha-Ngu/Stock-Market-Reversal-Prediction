import hashlib
import json
import numpy as np
import pandas as pd
import pytest
from reversalwatch.data import (ROOT, TICKERS, FEATURES, HORIZONS, load_prices, load_vix,
                                compute_features, forward_event_labels, split_task,
                                TRAIN_END, TEST_START)


def test_raw_stocks_are_available():
    for ticker in TICKERS:
        frame = load_prices(ROOT/'data'/'raw'/'stocks'/f'{ticker}.csv')
        assert len(frame) == 2225
        assert frame.index.is_unique


def test_benchmarks_are_present():
    for name in ('SPY', 'QQQ'):
        assert len(load_prices(ROOT/'data'/'raw'/'benchmarks'/f'{name}.csv')) >= 2200


def test_invalid_price_data(tmp_path):
    file = tmp_path/'bad.csv'
    file.write_text('Date,Open,High,Low,Close,Adj Close,Volume\n2020-01-01,1,1,1,1,-1,10\n')
    with pytest.raises(ValueError):
        load_prices(file)


def test_vix_series_available():
    assert load_vix(ROOT/'data'/'raw'/'market'/'VIXCLS.csv').notna().sum() > 2000


def test_panel_shape(panel):
    assert len(panel) == 22250
    assert len(FEATURES) == 10
    assert HORIZONS == (30,)
    assert set(TICKERS) == set(panel.Ticker)
    assert len(panel[['date','Ticker']].drop_duplicates()) == len(panel)
    assert 'label_30' in panel and 'label_10' not in panel


def test_momentum_calculation(panel):
    frame = panel.loc[panel.Ticker.eq('AAPL')].sort_values('date').reset_index(drop=True)
    i = 140
    assert frame.loc[i,'mom20'] == pytest.approx(frame.loc[i,'adj_close']/frame.loc[i-20,'adj_close'] - 1)


def test_volume_uses_past_average(panel):
    frame = panel.loc[panel.Ticker.eq('NVDA')].sort_values('date').reset_index(drop=True)
    prices = load_prices(ROOT/'data'/'raw'/'stocks'/'NVDA.csv')
    i = 90
    assert frame.loc[i,'volume_ratio'] == pytest.approx(prices['Volume'].iloc[i]/prices['Volume'].iloc[i-20:i].mean())


@pytest.mark.parametrize('direction,event', [('up', True), ('up', False), ('down', True), ('down', False)])
def test_reversal_definition(direction, event):
    price = np.full(51, 100.0)
    price[20] = 94 if direction == 'up' else 106
    price[21:] = price[20]*(1 + (0.09 if event else 0.06)*(1 if direction == 'up' else -1))
    values = pd.Series(price, index=pd.bdate_range('2020-01-01', periods=51))
    labels = forward_event_labels(values)
    assert labels.loc[values.index[20], 'direction'] == direction
    assert int(labels.loc[values.index[20], 'label_30']) == int(event)


def test_last_30_dates_cannot_be_labeled(panel):
    for _, frame in panel.groupby('Ticker'):
        assert frame.sort_values('date').tail(30).label_30.isna().all()


def test_neutral_dates_unlabeled(panel):
    assert panel.loc[panel.direction.eq('neutral'), 'label_30'].isna().all()


@pytest.mark.parametrize('direction', ['up', 'down'])
def test_chronological_splits_purge_lookahead(panel, direction):
    groups = split_task(panel, direction, 30)
    assert (groups['train'].date < TRAIN_END).all()
    assert (pd.to_datetime(groups['train'].label_end_30) < TRAIN_END).all()
    assert (groups['validation'].date >= TRAIN_END).all()
    assert (pd.to_datetime(groups['validation'].label_end_30) < TEST_START).all()
    assert (groups['test'].date >= TEST_START).all()
    assert all(frame.direction.eq(direction).all() for frame in groups.values())


def test_future_prices_cannot_change_current_features():
    stock = load_prices(ROOT/'data'/'raw'/'stocks'/'NVDA.csv')
    spy = load_prices(ROOT/'data'/'raw'/'benchmarks'/'SPY.csv')['Adj Close']
    qqq = load_prices(ROOT/'data'/'raw'/'benchmarks'/'QQQ.csv')['Adj Close']
    vix = load_vix(ROOT/'data'/'raw'/'market'/'VIXCLS.csv')
    normal = compute_features(stock, spy, qqq, vix)
    future = stock.copy()
    future.loc[future.index[121:], 'Adj Close'] *= 1.5
    future.loc[future.index[121:], 'Volume'] *= 2
    modified = compute_features(future, spy, qqq, vix)
    np.testing.assert_allclose(normal.iloc[120], modified.iloc[120], equal_nan=True)


def test_sha256_manifest(root):
    data = json.loads((root/'data'/'processed'/'data_manifest.json').read_text())
    assert len(data['inputs']) == 14
    for entry in data['inputs']:
        assert '\\' not in entry['path']
        source = root/entry['path']
        assert hashlib.sha256(source.read_bytes()).hexdigest() == entry['sha256']
