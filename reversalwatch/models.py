"""Two interpretable supervised baselines with chronological model evaluation."""
from __future__ import annotations
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import ROOT, FEATURES, HORIZONS, split_task

SEED = 42
NAMES = ('logistic_regression', 'random_forest')


def make_model(name: str, complexity: str = 'regular') -> Pipeline:
    """Factory: all preprocessing is inside the fitted training-only pipeline."""
    if name == 'logistic_regression':
        model = LogisticRegression(max_iter=1200, class_weight='balanced', random_state=SEED)
        return Pipeline([('imputer', SimpleImputer(strategy='median')),
                         ('scaler', StandardScaler()), ('model', model)])
    if name == 'random_forest':
        options = {
            'simple': {'max_depth': 3, 'min_samples_leaf': 70},
            'regular': {'max_depth': 8, 'min_samples_leaf': 20},
            'complex': {'max_depth': None, 'min_samples_leaf': 1},
        }
        if complexity not in options:
            raise ValueError('Forest complexity must be simple, regular, or complex')
        model = RandomForestClassifier(n_estimators=100, class_weight='balanced_subsample',
                                       random_state=SEED, n_jobs=1, **options[complexity])
        return Pipeline([('imputer', SimpleImputer(strategy='median')), ('model', model)])
    raise ValueError(f'Unknown supervised model: {name}')


def best_threshold(actual: np.ndarray, probabilities: np.ndarray) -> float:
    """Threshold selection uses validation outcomes only, never test outcomes."""
    actual = np.asarray(actual, dtype=int)
    prob = np.asarray(probabilities, dtype=float)
    candidates = np.round(np.arange(.20, .801, .025), 3)
    scores = [f1_score(actual, prob >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def score_predictions(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """All reported classification metrics and confusion counts in one place."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(y) != len(p) or not len(y) or not np.isfinite(p).all():
        raise ValueError('Nonempty, finite, matching probabilities and labels required')
    if not np.isin(y, [0, 1]).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Labels must be binary and probabilities in [0,1]')
    hat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, hat, labels=[0,1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        'n': int(len(y)), 'events': int(y.sum()), 'event_rate': float(y.mean()),
        'accuracy': float(accuracy_score(y, hat)),
        'precision': float(precision_score(y, hat, zero_division=0)),
        'recall': float(recall_score(y, hat, zero_division=0)),
        'f1': float(f1_score(y, hat, zero_division=0)),
        'roc_auc': float(roc_auc_score(y, p)) if both else float('nan'),
        'average_precision': float(average_precision_score(y, p)) if both else float('nan'),
        'brier': float(brier_score_loss(y, p)),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }


def evaluate_one(panel: pd.DataFrame, name: str, direction: str, horizon: int,
                 features: tuple[str, ...] = FEATURES, complexity: str = 'regular',
                 save_model: Path | None = None) -> tuple[pd.DataFrame,pd.DataFrame, Pipeline]:
    """Fit a classifier once, score all three periods, return held-out predictions."""
    groups = split_task(panel, direction, horizon)
    label = f'label_{horizon}'
    model = make_model(name, complexity)
    model.fit(groups['train'][list(features)], groups['train'][label].astype(int))
    val = groups['validation']
    val_prob = model.predict_proba(val[list(features)])[:, 1]
    threshold = best_threshold(val[label].astype(int), val_prob)
    metrics = []
    test_rows = None
    for split_name, observations in groups.items():
        y = observations[label].astype(int).to_numpy()
        prob = val_prob if split_name == 'validation' else model.predict_proba(observations[list(features)])[:, 1]
        m = score_predictions(y, prob, threshold)
        m.update(model=name, direction=direction, horizon=horizon, split=split_name,
                 threshold=threshold, feature_set='full' if tuple(features) == FEATURES else 'custom',
                 complexity=complexity)
        metrics.append(m)
        if split_name == 'test':
            test_rows = observations[['date','Ticker', label]].rename(columns={label:'actual'}).copy()
            test_rows['actual'] = test_rows['actual'].astype(int)
            test_rows['probability'] = prob
            test_rows['prediction'] = (prob >= threshold).astype(int)
            test_rows['model'] = name
            test_rows['direction'] = direction
            test_rows['horizon'] = horizon
            test_rows['threshold'] = threshold
    if save_model is not None:
        save_model.parent.mkdir(parents=True,exist_ok=True)
        dump(model, save_model)
    return pd.DataFrame(metrics),test_rows,model


def run_supervised(panel: pd.DataFrame, root: Path = ROOT,
                   horizons: tuple[int,...] = HORIZONS) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Experiment 1: exactly two models x two directions x four horizons."""
    rows=[]; predictions=[]
    for horizon in horizons:
        for direction in ('up','down'):
            for name in NAMES:
                metrics, pred, _ = evaluate_one(panel, name, direction, horizon,
                    save_model=root/'artifacts'/'models'/f'{name}_{direction}_{horizon}.joblib')
                rows.append(metrics);predictions.append(pred)
                test = metrics.loc[metrics['split']=='test'].iloc[0]
                print(f'  exp1 {name:20s} {direction:4s} {horizon:2d}d: '
                      f'AP={test.average_precision:.3f} F1={test.f1:.3f} '
                      f'FP={int(test.fp)}',flush=True)
    metric_frame = pd.concat(rows, ignore_index=True)
    prediction_frame = pd.concat(predictions, ignore_index=True)
    out=root/'outputs'/'tables';out.mkdir(parents=True,exist_ok=True)
    metric_frame.to_csv(out/'exp1_model_metrics.csv', index=False, float_format='%.8g')
    prediction_frame.to_csv(out/'exp1_test_predictions.csv', index=False, float_format='%.8g')
    return metric_frame,prediction_frame
