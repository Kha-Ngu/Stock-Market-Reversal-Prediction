import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from reversalwatch.models import NAMES,make_model,score_predictions,best_threshold

@pytest.mark.parametrize('name',NAMES)
def test_model_factory(name):
    p=make_model(name)
    assert isinstance(p,Pipeline)
    assert 'imputer' in p.named_steps
    assert hasattr(p,'predict_proba')

@pytest.mark.parametrize('complexity',['simple','regular','complex'])
def test_random_forest_complexity_options(complexity):
    model=make_model('random_forest',complexity)
    assert model.named_steps['model'].n_estimators==100
    assert model.named_steps['model'].random_state==42

def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):make_model('k_nearest_neighbors')

def test_metrics_perfect():
    result=score_predictions([0,1,0,1],[.1,.9,.05,.8],.5)
    for k in ('accuracy','precision','recall','f1','roc_auc','average_precision'):
        assert result[k]==pytest.approx(1)
    assert (result['tn'],result['fp'],result['fn'],result['tp'])==(2,0,0,2)

def test_metrics_confused():
    m=score_predictions([0,1,0,1],[.9,.1,.2,.8],.5)
    assert m['tp']==1 and m['fp']==1 and m['tn']==1 and m['fn']==1
    assert m['precision']==.5 and m['recall']==.5 and m['f1']==.5

def test_metrics_probability_validation():
    for actual,prob in [([0,1],[.2,np.nan]),([0,1],[.2,1.2]),([0,2],[.2,.8]),([0],[.1,.2])]:
        with pytest.raises(ValueError):score_predictions(actual,prob,.5)

def test_metrics_one_class_does_not_crash():
    m=score_predictions([0,0,0],[.2,.3,.1],.5)
    assert np.isnan(m['roc_auc']) and np.isnan(m['average_precision'])

def test_threshold_requires_validation_no_future_values():
    result=best_threshold([0,1,1,0],[.2,.8,.7,.1])
    assert .20<=result<=.80
    assert result==best_threshold([0,1,1,0],[.2,.8,.7,.1])
