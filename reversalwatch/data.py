"""Deterministic, point-in-time market panel construction.

Features at time t use only values at or before t. Forward prices are
read ONLY to create target labels and are never included in X.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TICKERS = ('NVDA', 'AMD', 'AVGO', 'MSFT', 'GOOG', 'AMZN', 'META', 'AAPL', 'TSLA', 'INTC')
HORIZONS = (10, 20, 30, 60)
FEATURES = ('mom5', 'mom20', 'mom60', 'volume_ratio', 'volatility20',
            'ma_gap20', 'spy_mom20', 'qqq_mom20', 'vix', 'vix_change5')
STOCK_FEATURES = FEATURES[:6]
MARKET_RETURNS = FEATURES[:8]
TRAIN_END = pd.Timestamp('2023-01-01')
TEST_START = pd.Timestamp('2025-01-01')


def load_prices(path: Path) -> pd.DataFrame:
    """Read one user-supplied daily OHLCV CSV; reject malformed data."""
    if not path.exists():
        raise FileNotFoundError(f'Missing source data: {path}')
    raw = pd.read_csv(path)
    required = {'Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f'{path.name} missing required columns: {sorted(missing)}')
    raw['Date'] = pd.to_datetime(raw['Date'], errors='raise')
    for col in required - {'Date'}:
        raw[col] = pd.to_numeric(raw[col], errors='raise')
    raw = raw.sort_values('Date').drop_duplicates('Date', keep='last')
    if raw.empty or raw['Date'].isna().any() or (raw['Adj Close'] <= 0).any():
        raise ValueError(f'Invalid dates / adjusted closing prices in {path.name}')
    if (raw['Volume'] < 0).any() or not np.isfinite(raw[['Adj Close','Volume']]).all().all():
        raise ValueError(f'Nonfinite prices or negative volumes in {path.name}')
    return raw.set_index('Date').sort_index()


def load_vix(path: Path) -> pd.Series:
    """Missing observations are retained here; align using past-only forward fill."""
    df = pd.read_csv(path)
    if not {'observation_date', 'VIXCLS'}.issubset(df):
        raise ValueError('Expected observation_date,VIXCLS in VIXCLS.csv')
    dates = pd.to_datetime(df['observation_date'], errors='raise')
    vals = pd.to_numeric(df['VIXCLS'].replace('.', np.nan), errors='coerce')
    if (vals.dropna() < 0).any():
        raise ValueError('VIX must be nonnegative')
    return pd.Series(vals.to_numpy(dtype=float), index=dates, name='vix').sort_index()


def forward_event_labels(prices: pd.Series, horizons: tuple[int, ...] = HORIZONS,
                         prior_threshold: float = .05, reverse_threshold: float = .08,
                         prior_days: int = 20) -> pd.DataFrame:
    """Testable target definition; future close is NEVER used as a predictor.

    For a prior negative trend <= -5%, label upward reversal when ANY
    of the next H adjusted closes is >= (1+8%) * current close.
    For a prior positive trend >= +5%, label downward reversal when ANY
    next H adjusted close is <= (1-8%) * current close.
    Neutral trends and incomplete full windows have missing labels.
    """
    if any(h <= 0 for h in horizons):
        raise ValueError('Horizons must be positive')
    if not 0 < prior_threshold < 1 or not 0 < reverse_threshold < 1:
        raise ValueError('Thresholds must be between zero and one')
    p = prices.astype(float)
    momentum = p / p.shift(prior_days) - 1
    direction = pd.Series('neutral', index=p.index, dtype='object')
    direction.loc[momentum >= prior_threshold] = 'down'
    direction.loc[momentum <= -prior_threshold] = 'up'
    out = pd.DataFrame({'direction': direction}, index=p.index)
    for h in horizons:
        shifted = pd.concat([p.shift(-k) for k in range(1, h + 1)], axis=1)
        available = p.shift(-h).notna()
        min_change = shifted.min(axis=1) / p - 1
        max_change = shifted.max(axis=1) / p - 1
        event = ((direction.eq('up') & max_change.ge(reverse_threshold)) |
                 (direction.eq('down') & min_change.le(-reverse_threshold)))
        label = pd.Series(np.nan, index=p.index)
        eligible = available & direction.ne('neutral')
        label.loc[eligible] = event.loc[eligible].astype(int)
        out[f'label_{h}'] = label
        out[f'label_end_{h}'] = pd.Series(p.index, index=p.index).shift(-h)
    return out


def compute_features(prices: pd.DataFrame, spy: pd.Series, qqq: pd.Series,
                     vix: pd.Series) -> pd.DataFrame:
    """Compute exactly 10 features; rolling volume baseline excludes today."""
    p = prices['Adj Close'].astype(float)
    vol = prices['Volume'].astype(float)
    out = pd.DataFrame(index=p.index)
    for days in (5, 20, 60):
        out[f'mom{days}'] = p.pct_change(days, fill_method=None)
    out['volume_ratio'] = vol / vol.shift(1).rolling(20, min_periods=15).mean().replace(0, np.nan)
    out['volatility20'] = p.pct_change(fill_method=None).rolling(20, min_periods=15).std()
    out['ma_gap20'] = p / p.rolling(20, min_periods=20).mean() - 1
    # Market prices: require same-day observations, never backfill from future.
    out['spy_mom20'] = spy.reindex(p.index).pct_change(20, fill_method=None)
    out['qqq_mom20'] = qqq.reindex(p.index).pct_change(20, fill_method=None)
    # Missing VIX observations use most recent earlier available value only.
    out['vix'] = vix.reindex(p.index, method='ffill')
    out['vix_change5'] = out['vix'].pct_change(5, fill_method=None)
    return out[list(FEATURES)]


def build_panel(source: Path | None = None, prior_threshold: float = .05,
                reverse_threshold: float = .08) -> pd.DataFrame:
    src = source or ROOT / 'data' / 'raw'
    bench = {t: load_prices(src / 'benchmarks' / f'{t}.csv') for t in ('SPY','QQQ')}
    vix = load_vix(src / 'market' / 'VIXCLS.csv')
    rows = []
    for ticker in TICKERS:
        prices = load_prices(src / 'stocks' / f'{ticker}.csv')
        feats = compute_features(prices, bench['SPY']['Adj Close'], bench['QQQ']['Adj Close'], vix)
        labels = forward_event_labels(prices['Adj Close'], prior_threshold=prior_threshold,
                                      reverse_threshold=reverse_threshold)
        temp = pd.concat([prices[['Adj Close', 'Volume']].rename(columns={
            'Adj Close':'adj_close', 'Volume':'volume'}), feats, labels], axis=1)
        temp.index.name = 'date'
        temp = temp.reset_index()
        temp['Ticker'] = ticker
        rows.append(temp)
    result = pd.concat(rows, ignore_index=True).sort_values(['date','Ticker']).reset_index(drop=True)
    if len(result) < 20000 or result.duplicated(['date', 'Ticker']).any():
        raise ValueError('Unexpected number of rows or duplicate stock dates')
    return result


def split_task(panel: pd.DataFrame, direction: str, horizon: int) -> dict[str,pd.DataFrame]:
    """Purge rows whose future label window crosses the next split boundary."""
    if direction not in {'up','down'} or horizon not in HORIZONS:
        raise ValueError('Invalid direction or prediction horizon')
    label = f'label_{horizon}'
    end = pd.to_datetime(panel[f'label_end_{horizon}'])
    eligible = panel['direction'].eq(direction) & panel[label].notna()
    train = eligible & panel.date.lt(TRAIN_END) & end.lt(TRAIN_END)
    val = eligible & panel.date.ge(TRAIN_END) & panel.date.lt(TEST_START) & end.lt(TEST_START)
    test = eligible & panel.date.ge(TEST_START)
    output = {'train': panel.loc[train].copy(), 'validation': panel.loc[val].copy(),
              'test': panel.loc[test].copy()}
    if any(a.empty for a in output.values()):
        raise ValueError(f'No eligible data for {direction}, {horizon}: {[len(x) for x in output.values()]}')
    return output


def input_inventory(source: Path | None = None) -> dict:
    source = source or ROOT/'data'/'raw'
    files = sorted((* (source/'stocks').glob('*.csv'), *(source/'benchmarks').glob('*.csv'),
                    *(source/'market').glob('*.csv')))
    return {'inputs': [{'path': str(p.relative_to(ROOT)),
                        'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                        'bytes': p.stat().st_size} for p in files]}


def save_panel(path: Path | None = None) -> pd.DataFrame:
    path = path or ROOT / 'data' / 'processed' / 'panel.csv'
    p = build_panel()
    path.parent.mkdir(parents=True, exist_ok=True)
    p.to_csv(path, index=False, float_format='%.10g')
    (path.parent/'data_manifest.json').write_text(json.dumps({
        'rows': len(p), 'tickers': list(TICKERS), 'features': list(FEATURES),
        'first_date': str(p.date.min().date()), 'last_date': str(p.date.max().date()),
        'reversal_rule': '5 percent / prior 20 days; 8 percent opposite / future H sessions',
        **input_inventory()
    }, indent=2)+'\n', encoding='utf8')
    return p
