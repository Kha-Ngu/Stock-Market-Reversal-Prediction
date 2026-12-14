import numpy as np
import pytest
from reversalwatch.models import make_model, score_predictions, best_threshold


@pytest.mark.parametrize('name', ['logistic_regression','random_forest'])
def test_model_factory(name):
    model = make_model(name)
    assert 'imputer' in model.named_steps
    assert hasattr(model, 'predict_proba')


def test_invalid_model_name():
    with pytest.raises(ValueError):
        make_model('unknown')


def test_perfect_classification():
    m = score_predictions([0,1,0,1], [.1,.9,.05,.8], .5)
    assert (m['tp'], m['fp'], m['fn'], m['tn']) == (2,0,0,2)
    assert m['f1'] == pytest.approx(1)
    assert m['average_precision'] == pytest.approx(1)


def test_false_positive_count():
    m = score_predictions([0,1,0,1], [.9,.1,.2,.8], .5)
    assert (m['tp'],m['fp'],m['fn'],m['tn']) == (1,1,1,1)


def test_invalid_probabilities_rejected():
    with pytest.raises(ValueError):
        score_predictions([0,1], [.1,1.5], .5)


def test_validation_threshold_is_deterministic():
    y=[0,1,1,0]
    p=[.2,.8,.7,.1]
    assert best_threshold(y,p) == best_threshold(y,p)
