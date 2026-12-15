"""Read the bundled CSV files and build the stock-reversal dataset.

There are only six inputs. All six use information known on the current
trading day; prices from later days are used only to make the answer label.

Sources: 
1. Yahoo Finance (stocks and SPY benchmark)
2. FRED (VIX)
3. https://pandas.pydata.org/docs/reference/api/pandas.Series.pct_change.html
4. https://pandas.pydata.org/docs/reference/api/pandas.Series.rolling.html
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TICKERS = ('NVDA', 'AMD', 'AVGO', 'MSFT', 'GOOG',
           'AMZN', 'META', 'AAPL', 'TSLA', 'INTC')
FEATURES = ('mom5', 'mom20', 'volume_ratio', 'volatility20', 'spy_mom20', 'vix')
HORIZON = 30
TEST_START = pd.Timestamp('2025-01-01')


def load_prices(path):
    """Load adjusted closing prices and volume in chronological order."""
    frame = pd.read_csv(path, parse_dates=['Date'])
    required = {'Date', 'Adj Close', 'Volume'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing required columns in {path}')
    return frame.sort_values('Date').drop_duplicates('Date').set_index('Date')


def make_labels(prices):
    """Define a 30-day reversal, separately for prior rises and declines.

    A prior 20-day decrease of at least 5% qualifies for an UP reversal.
    A prior 20-day increase of at least 5% qualifies for a DOWN reversal.
    The answer is 1 if any of the next 30 closes move at least 8% against
    the earlier trend; otherwise it is 0. A missing future window has no label.
    """
    previous_return = prices.pct_change(20, fill_method=None)
    direction = pd.Series('neutral', index=prices.index)
    direction.loc[previous_return <= -.05] = 'up'
    direction.loc[previous_return >= .05] = 'down'

    # Shift backward to inspect tomorrow through 30 sessions from now.
    # Future prices below are TARGET DATA, never model input features.
    future = pd.concat([prices.shift(-days) for days in range(1, HORIZON + 1)], axis=1)
    rises = future.max(axis=1) / prices - 1
    falls = future.min(axis=1) / prices - 1
    did_reverse = ((direction.eq('up') & rises.ge(.08)) |
                   (direction.eq('down') & falls.le(-.08)))
    complete_window = prices.shift(-HORIZON).notna()

    label = pd.Series(np.nan, index=prices.index)
    usable = complete_window & direction.ne('neutral')
    label.loc[usable] = did_reverse.loc[usable].astype(int)
    # Keep the final date for each label to avoid train/test overlap.
    label_end = pd.Series(prices.index, index=prices.index).shift(-HORIZON)
    return pd.DataFrame({'direction': direction, 'label_30': label,
                         'label_end_30': label_end})


def build_panel():
    """Combine stock features and labels for the ten bundled stocks."""
    raw = ROOT / 'data' / 'raw'
    spy = load_prices(raw / 'benchmarks' / 'SPY.csv')['Adj Close']

    vix_frame = pd.read_csv(raw / 'market' / 'VIXCLS.csv', parse_dates=['observation_date'])
    # FRED marks unavailable values with a dot. Keep only available values.
    vix = pd.Series(pd.to_numeric(vix_frame['VIXCLS'].replace('.', np.nan), errors='coerce').to_numpy(),
                    index=vix_frame['observation_date']).sort_index()

    frames = []
    for ticker in TICKERS:
        raw_stock = load_prices(raw / 'stocks' / f'{ticker}.csv')
        price = raw_stock['Adj Close']
        volume = raw_stock['Volume']
        features = pd.DataFrame(index=price.index)

        # pandas pct_change measures the fractional price change:
        # https://pandas.pydata.org/docs/reference/api/pandas.Series.pct_change.html
        features['mom5'] = price.pct_change(5, fill_method=None)
        features['mom20'] = price.pct_change(20, fill_method=None)

        # Compare today's volume with the previous 20 days' average.
        # shift(1) keeps today's volume out of that average.
        # https://pandas.pydata.org/docs/reference/api/pandas.Series.rolling.html
        features['volume_ratio'] = volume / volume.shift(1).rolling(20).mean()
        features['volatility20'] = price.pct_change(fill_method=None).rolling(20).std()

        # Public market indicators; VIX missing dates use the last known value,
        # never a future value. See pandas reindex documentation:
        # https://pandas.pydata.org/docs/reference/api/pandas.Series.reindex.html
        features['spy_mom20'] = spy.reindex(price.index).pct_change(20, fill_method=None)
        features['vix'] = vix.reindex(price.index, method='ffill')

        labeled = pd.concat([features, make_labels(price)], axis=1)
        labeled.index.name = 'date'
        labeled = labeled.reset_index()
        labeled['Ticker'] = ticker
        frames.append(labeled)

    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(['date', 'Ticker']).reset_index(drop=True)


def split_data(panel, direction):
    """Use 2018–2024 for training and 2025–2026 for final testing.

    The 30-day future answer window of a training row must end BEFORE
    the test period starts. This avoids looking ahead over the boundary.
    """
    rows = panel.loc[panel['direction'].eq(direction) & panel['label_30'].notna()]
    label_end = pd.to_datetime(rows['label_end_30'])
    train = rows.loc[rows['date'].lt(TEST_START) & label_end.lt(TEST_START)]
    test = rows.loc[rows['date'].ge(TEST_START)]
    if train.empty or test.empty:
        raise ValueError(f'No train or test observations for {direction}')
    return train, test


def save_panel():
    """Write one processed CSV and a short human-readable data description."""
    panel = build_panel()
    out = ROOT / 'data' / 'processed'
    out.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out / 'panel.csv', index=False)
    manifest = {
        'rows': len(panel), 'stocks': list(TICKERS), 'features': list(FEATURES),
        'prediction_days': HORIZON, 'test_starts': str(TEST_START.date()),
        'event_rule': 'Prior 20-day move >= 5%; opposite move >= 8% within next 30 days',
    }
    (out / 'data_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return panel
