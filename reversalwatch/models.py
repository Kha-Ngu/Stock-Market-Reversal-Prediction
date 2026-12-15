"""The two small machine-learning experiments for ReversalWatch.

Experiment 1: Logistic Regression versus Random Forest.
Experiment 2: Those same models with 6 features versus 3 PCA components.

Sources: 
1. https://scikit-learn.org/stable/modules/compose.html
2. https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
3. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
4. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
5. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
6. https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html
7. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
8. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
9. https://joblib.readthedocs.io/en/stable/persistence.html
"""

import pandas as pd
from joblib import dump
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import ROOT, FEATURES, split_data

MODEL_NAMES = ('logistic_regression', 'random_forest')


def make_model(name, use_pca=False):
    """Make a model with preprocessing fitted only on the training data.

    PCA reduces 6 original columns to 3 new components. Scaling before PCA
    matters because dollars, volume ratios, and VIX have different units.
    A pipeline prevents accidentally fitting the scaler or PCA on test data.

    Sources:
    https://scikit-learn.org/stable/modules/compose.html
    https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
    https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
    """
    if name == 'logistic_regression':
        # https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
        classifier = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    elif name == 'random_forest':
        # https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
        classifier = RandomForestClassifier(n_estimators=100, max_depth=8,
                                            min_samples_leaf=20, random_state=42)
    else:
        raise ValueError(f'Unknown model: {name}')

    # Missing early rolling-window values are filled using training medians.
    # https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html
    steps = [('imputer', SimpleImputer(strategy='median'))]
    if name == 'logistic_regression' or use_pca:
        steps.append(('scaler', StandardScaler()))
    if use_pca:
        steps.append(('pca', PCA(n_components=3)))
    steps.append(('model', classifier))
    return Pipeline(steps)


def calculate_metrics(actual, probability):
    """Use AP for ranking quality and a simple 0.5 cutoff for predictions.

    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
    """
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, prediction, labels=[0, 1]).ravel()
    return {
        'n': len(actual), 'events': int(actual.sum()),
        'event_rate': float(actual.mean()),
        'average_precision': average_precision_score(actual, probability),
        'precision': precision_score(actual, prediction, zero_division=0),
        'recall': recall_score(actual, prediction, zero_division=0),
        'f1': f1_score(actual, prediction, zero_division=0),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }


def fit_and_test(train, test, name, use_pca=False):
    """Train one classifier and return its final test metrics and predictions."""
    model = make_model(name, use_pca)
    model.fit(train[list(FEATURES)], train['label_30'].astype(int))
    actual = test['label_30'].astype(int).to_numpy()
    probability = model.predict_proba(test[list(FEATURES)])[:, 1]
    metrics = calculate_metrics(actual, probability)
    if use_pca:
        # Fraction of input-feature variation retained by the three components.
        # This does NOT measure how much target information PCA preserves.
        metrics['pca_variance'] = float(model.named_steps['pca'].explained_variance_ratio_.sum())
    else:
        metrics['pca_variance'] = None
    predictions = test[['date', 'Ticker']].copy()
    predictions['actual'] = actual
    predictions['probability'] = probability
    predictions['prediction'] = (probability >= .5).astype(int)
    return model, metrics, predictions


def run_experiment1(panel):
    """Compare 2 models for upward and downward reversals (4 fitted models)."""
    results, prediction_frames = [], []
    folder = ROOT / 'artifacts' / 'models'
    folder.mkdir(parents=True, exist_ok=True)
    for direction in ('up', 'down'):
        train, test = split_data(panel, direction)
        for name in MODEL_NAMES:
            model, metrics, predictions = fit_and_test(train, test, name)
            # Save the four ordinary (non-PCA) models for reuse.
            # https://joblib.readthedocs.io/en/stable/persistence.html
            dump(model, folder / f'{name}_{direction}_30.joblib')
            results.append({'direction': direction, 'model': name, **metrics})
            predictions['direction'] = direction
            predictions['model'] = name
            prediction_frames.append(predictions)
            print(f'  {name} {direction}: AP={metrics["average_precision"]:.3f}, '
                  f'F1={metrics["f1"]:.3f}')

    out = ROOT / 'outputs' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out / 'exp1_model_metrics.csv', index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(out / 'exp1_test_predictions.csv', index=False)


def run_experiment2(panel):
    """Compare the original 6 inputs with 3 PCA inputs on identical test rows."""
    results = []
    for direction in ('up', 'down'):
        train, test = split_data(panel, direction)
        for name in MODEL_NAMES:
            for use_pca in (False, True):
                _, metrics, _ = fit_and_test(train, test, name, use_pca)
                version = 'pca_3' if use_pca else 'original_6'
                results.append({'direction': direction, 'model': name,
                                'features': version, **metrics})
                print(f'  {name} {direction} {version}: AP={metrics["average_precision"]:.3f}')

    out = ROOT / 'outputs' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out / 'exp2_pca_comparison.csv', index=False)
