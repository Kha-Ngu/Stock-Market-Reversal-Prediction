"""Experiment 2: compare stock-only and full-market inputs on matching dates."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from .data import ROOT, FEATURES, STOCK_FEATURES, split_task
from .models import NAMES, best_threshold, make_model, score_predictions

FEATURE_SETS = {'stock_only': STOCK_FEATURES, 'stock_and_market': FEATURES}


def run_feature_comparison(panel: pd.DataFrame, root: Path = ROOT) -> pd.DataFrame:
    """Same date splits and labels; only the selected columns differ.

    All preprocessing and model fitting use the training observations.
    Classification thresholds are selected on validation observations only.
    """
    results = []
    for direction in ('up', 'down'):
        groups = split_task(panel, direction, 30)
        target = 'label_30'
        for model_name in NAMES:
            for feature_set, columns in FEATURE_SETS.items():
                classifier = make_model(model_name)
                classifier.fit(groups['train'][list(columns)], groups['train'][target].astype(int))
                valid = groups['validation']
                valid_prob = classifier.predict_proba(valid[list(columns)])[:, 1]
                cutoff = best_threshold(valid[target].to_numpy(dtype=int), valid_prob)
                for split, frame in groups.items():
                    y = frame[target].to_numpy(dtype=int)
                    probabilities = valid_prob if split == 'validation' else classifier.predict_proba(frame[list(columns)])[:, 1]
                    row = score_predictions(y, probabilities, cutoff)
                    results.append({'direction': direction, 'model': model_name,
                                    'feature_set': feature_set, 'horizon': 30, 'split': split,
                                    'threshold': cutoff, **row})
                test_ap = results[-1]['average_precision']
                print(f'  exp2 {model_name:20s} {direction:4s} {feature_set:17s}: AP={test_ap:.3f}', flush=True)
    out = root / 'outputs' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(results)
    result.to_csv(out / 'exp2_feature_comparison.csv', index=False, float_format='%.8g')
    return result
