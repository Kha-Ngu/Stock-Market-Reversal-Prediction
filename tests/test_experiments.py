import pandas as pd
import pytest
from reversalwatch.data import FEATURES, STOCK_FEATURES
from reversalwatch.experiments import FEATURE_SETS


def test_feature_sets_have_six_and_ten_inputs():
    assert tuple(FEATURE_SETS['stock_only']) == tuple(STOCK_FEATURES)
    assert tuple(FEATURE_SETS['stock_and_market']) == tuple(FEATURES)
    assert len(STOCK_FEATURES) == 6 and len(FEATURES) == 10


@pytest.mark.parametrize('direction', ['up','down'])
def test_same_observations_in_feature_comparison(root,direction):
    frame = pd.read_csv(root/'outputs'/'tables'/'exp2_feature_comparison.csv')
    test=frame.loc[frame.direction.eq(direction) & frame.split.eq('test')]
    assert len(test) == 4
    assert test.n.nunique() == 1
    assert test.events.nunique() == 1


def test_comparison_rows_and_scores(root):
    frame = pd.read_csv(root/'outputs'/'tables'/'exp2_feature_comparison.csv')
    assert len(frame) == 24
    assert set(frame.feature_set) == set(FEATURE_SETS)
    assert frame.average_precision.between(0,1).all()


def test_metrics_have_complete_splits(metrics):
    assert len(metrics) == 12
    assert set(metrics.split) == {'train','validation','test'}
    assert set(metrics.horizon) == {30}
    assert set(metrics.direction) == {'up','down'}
