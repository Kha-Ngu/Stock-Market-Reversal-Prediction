"""Ten basic checks for the university course project.

pytest documentation: https://docs.pytest.org/en/stable/getting-started.html
"""

import numpy as np
import pandas as pd
import pytest

from reversalwatch.data import (ROOT, FEATURES, TICKERS, TEST_START,
                                build_panel, load_prices, make_labels, split_data)
from reversalwatch.models import make_model


@pytest.fixture(scope='module')
def panel():
    # Reuse one built dataset rather than rebuilding it in every test.
    return build_panel()


def test_01_all_ten_stock_files_exist():
    for ticker in TICKERS:
        assert (ROOT / 'data' / 'raw' / 'stocks' / f'{ticker}.csv').is_file()


def test_02_dataset_has_ten_stocks_and_six_features(panel):
    assert len(panel) == 22250
    assert panel['Ticker'].nunique() == 10
    assert len(FEATURES) == 6
    assert set(FEATURES).issubset(panel.columns)


def test_03_20_day_return_is_correct(panel):
    aapl = panel.loc[panel.Ticker.eq('AAPL')].reset_index(drop=True)
    raw = load_prices(ROOT / 'data' / 'raw' / 'stocks' / 'AAPL.csv')
    # Compare a saved calculated feature to the basic percentage-change formula.
    expected = raw['Adj Close'].iloc[50] / raw['Adj Close'].iloc[30] - 1
    assert aapl.loc[50, 'mom20'] == pytest.approx(expected)


def test_04_upward_reversal_example():
    prices = pd.Series([100.] * 20 + [94.] + [103.] * 30,
                       index=pd.bdate_range('2020-01-01', periods=51))
    label = make_labels(prices).iloc[20]
    assert label['direction'] == 'up'
    assert label['label_30'] == 1


def test_05_downward_reversal_example():
    prices = pd.Series([100.] * 20 + [106.] + [96.] * 30,
                       index=pd.bdate_range('2020-01-01', periods=51))
    label = make_labels(prices).iloc[20]
    assert label['direction'] == 'down'
    assert label['label_30'] == 1


def test_06_final_30_days_have_no_future_labels(panel):
    for _, stock in panel.groupby('Ticker'):
        assert stock.tail(30)['label_30'].isna().all()


def test_07_train_test_split_avoids_future_lookahead(panel):
    for direction in ('up', 'down'):
        train, test = split_data(panel, direction)
        assert train['date'].lt(TEST_START).all()
        assert pd.to_datetime(train['label_end_30']).lt(TEST_START).all()
        assert test['date'].ge(TEST_START).all()


def test_08_logistic_regression_can_train(panel):
    train, test = split_data(panel, 'up')
    model = make_model('logistic_regression')
    model.fit(train[list(FEATURES)].head(600), train['label_30'].head(600).astype(int))
    assert model.predict_proba(test[list(FEATURES)].head(3)).shape == (3, 2)


def test_09_random_forest_with_pca_can_train(panel):
    train, test = split_data(panel, 'down')
    model = make_model('random_forest', use_pca=True)
    model.fit(train[list(FEATURES)].head(600), train['label_30'].head(600).astype(int))
    assert model.named_steps['pca'].n_components_ == 3
    assert np.isfinite(model.predict_proba(test[list(FEATURES)].head(3))).all()


def test_10_final_figures_and_models_exist():
    table_folder = ROOT / 'outputs' / 'tables'
    exp1 = pd.read_csv(table_folder / 'exp1_model_metrics.csv')
    exp2 = pd.read_csv(table_folder / 'exp2_pca_comparison.csv')
    assert len(exp1) == 4
    assert len(exp2) == 8
    assert set(exp2['features']) == {'original_6', 'pca_3'}
    assert len(list((ROOT / 'artifacts' / 'models').glob('*.joblib'))) == 4
    assert len(list((ROOT / 'outputs' / 'figures').glob('*.png'))) == 6
    assert len(list((ROOT / 'outputs' / 'figures').glob('*.pdf'))) == 6
