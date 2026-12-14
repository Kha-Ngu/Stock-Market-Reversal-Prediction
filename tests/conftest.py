"""Shared minimal fixtures; the grader runs all checks with one command."""
import sys
from pathlib import Path
import pytest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

@pytest.fixture(scope='session')
def root():return ROOT

@pytest.fixture(scope='session')
def panel():
    from reversalwatch.data import build_panel
    return build_panel()

@pytest.fixture(scope='session')
def metrics():return pd.read_csv(ROOT/'outputs'/'tables'/'exp1_model_metrics.csv')

@pytest.fixture(scope='session')
def predictions():return pd.read_csv(ROOT/'outputs'/'tables'/'exp1_test_predictions.csv',parse_dates=['date'])
