import pandas as pd
import pytest
import numpy as np
from joblib import load
from reversalwatch.data import FEATURES


@pytest.mark.parametrize('direction', ['up','down'])
@pytest.mark.parametrize('model', ['logistic_regression','random_forest'])
def test_saved_model_loads(root,panel,model,direction):
    path = root/'artifacts'/'models'/f'{model}_{direction}_30.joblib'
    fitted = load(path)
    sample = panel.loc[panel.direction.eq(direction) & panel.label_30.notna()].tail(4)
    values = fitted.predict_proba(sample[list(FEATURES)])
    assert values.shape == (4,2)
    assert np.isfinite(values).all()


def test_predictions_match_test_metrics(metrics,predictions):
    for _, row in metrics.loc[metrics.split.eq('test')].iterrows():
        frame = predictions.loc[predictions.direction.eq(row.direction) &
                                predictions.model.eq(row.model)]
        assert len(frame) == row.n
        assert int(frame.actual.sum()) == row.events
        assert int(((frame.actual == 0) & (frame.prediction == 1)).sum()) == row.fp


def test_six_figures_have_png_and_pdf(root):
    manifest = pd.read_csv(root/'outputs'/'tables'/'FIGURE_MANIFEST.csv')
    assert len(manifest) == 6
    for stem in manifest.figure:
        assert (root/'outputs'/'figures'/f'{stem}.png').stat().st_size > 2000
        assert (root/'outputs'/'figures'/f'{stem}.pdf').stat().st_size > 2000


def test_auto_generated_report(root):
    report = (root/'outputs'/'reports'/'RESULTS_SUMMARY.md').read_text()
    assert 'Experiment 1' in report and 'Experiment 2' in report
    assert 'Experiment 3' not in report
