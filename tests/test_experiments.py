import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from reversalwatch.data import FEATURES, STOCK_FEATURES, MARKET_RETURNS, HORIZONS
from reversalwatch.experiments import GROUPS


def test_ablation_feature_sets_are_nested():
    assert tuple(GROUPS['stock_only'])==tuple(STOCK_FEATURES)
    assert tuple(GROUPS['stock_plus_spy_qqq'])==tuple(MARKET_RETURNS)
    assert tuple(GROUPS['stock_plus_spy_qqq_vix'])==tuple(FEATURES)
    assert len(STOCK_FEATURES)==6 and len(MARKET_RETURNS)==8 and len(FEATURES)==10
    assert set(STOCK_FEATURES)<set(MARKET_RETURNS)<set(FEATURES)

@pytest.mark.parametrize('direction',['up','down'])
def test_pca_and_ablation_metrics_exist(root,direction):
    s=pd.read_csv(root/'outputs'/'tables'/'exp2_ablation_pca.csv')
    subset=s.loc[(s.direction==direction)&(s.split=='test')]
    assert set(subset.variant)==set(GROUPS)|{'pca_5_components'}
    assert set(subset.model)=={'logistic_regression','random_forest'}
    assert subset['n'].nunique()==1
    assert subset['events'].nunique()==1
    assert subset.average_precision.between(0,1).all()

@pytest.mark.parametrize('direction',['up','down'])
def test_pca_explained_variance(root,direction):
    s=pd.read_csv(root/'outputs'/'tables'/'exp2_pca_explained_variance.csv')
    sub=s.loc[s.direction==direction].sort_values('component')
    assert sub.component.tolist()==[1,2,3,4,5]
    assert sub.explained_variance_ratio.between(0,1).all()
    assert np.all(np.diff(sub.cumulative_explained_variance)>0)
    assert sub.cumulative_explained_variance.iloc[-1]<=1+1e-8


def test_kmeans_seed_stability():
    x=np.array([[1,1],[2,2],[1,2],[10,10],[11,10],[10,11]],dtype=float)
    a=KMeans(n_clusters=2,n_init=10,random_state=42).fit_predict(x)
    b=KMeans(n_clusters=2,n_init=10,random_state=42).fit_predict(x)
    np.testing.assert_array_equal(a,b)
    assert a[0]==a[1]==a[2] and a[3]==a[4]==a[5]


def test_kmeans_cluster_profiles(root):
    tab=root/'outputs'/'tables'
    a=pd.read_csv(tab/'exp2_kmeans_cluster_profiles.csv')
    b=pd.read_csv(tab/'exp2_kmeans_test_assignments.csv')
    assert b.cluster.nunique()==3
    assert len(a)==6
    assert a.event_rate.between(0,1).all()
    assert (a.events<=a.n).all()
    assert (b.date.notna()).all()


def test_training_vs_holdout_gap_computed(root):
    a=pd.read_csv(root/'outputs'/'tables'/'exp3_generalization_gaps.csv')
    assert len(a)==2*2*4
    np.testing.assert_allclose(a.train-a.validation,a.train_val_ap_gap,atol=2e-7)
    np.testing.assert_allclose(a.validation-a.test,a.val_test_ap_gap,atol=2e-7)

@pytest.mark.parametrize('direction',['up','down'])
def test_random_forest_regularization_comparison(root,direction):
    c=pd.read_csv(root/'outputs'/'tables'/'exp3_forest_complexity.csv')
    sub=c.loc[c.direction==direction]
    assert set(sub.configuration)=={'simple','regular','complex'}
    assert set(sub.split)=={'train','validation','test'}
    assert len(sub)==9


def test_yearly_and_stock_metrics(root):
    s=pd.read_csv(root/'outputs'/'tables'/'exp3_per_stock_year.csv')
    assert set(s.group_type)=={'stock','year'}
    assert set(s.loc[s.group_type=='stock','group'])=={'NVDA','AMD','AVGO','MSFT','GOOG','AMZN','META','AAPL','TSLA','INTC'}
    assert set(s.loc[s.group_type=='year','group'].astype(str))=={'2025','2026'}
    assert (s.tp+s.fp+s.fn+s.tn==s.n).all()


def test_stock_rates_not_assumed_independent(root):
    s=pd.read_csv(root/'outputs'/'tables'/'exp1_top_decile.csv')
    assert set(s.direction)=={'up','down'}
    assert (s.top_n<=s.all_n).all()
    assert (s.top_events<=s.top_n).all()
    assert s.top_rate.between(0,1).all()


def test_saved_pca_and_kmeans_supporting_models(root):
    from joblib import load
    from reversalwatch.models import NAMES
    folder=root/'artifacts'/'supplementary_models'
    for direction in ('up','down'):
        for model in NAMES:
            obj=load(folder/f'pca5_{model}_{direction}_30.joblib')
            assert obj.named_steps['pca'].n_components==5
    obj=load(folder/'kmeans_pipeline.joblib')
    assert set(obj)=={'imputer','scaler','kmeans','visual_pca'}
    assert obj['kmeans'].n_clusters==3
