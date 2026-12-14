"""Experiment 2 (public-data ablation + PCA + exploratory K-Means)
and Experiment 3 (overfitting/generalization).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from joblib import dump

from .data import ROOT, FEATURES, STOCK_FEATURES, MARKET_RETURNS, TRAIN_END, TEST_START, split_task
from .models import NAMES, SEED, best_threshold, evaluate_one, make_model, score_predictions

GROUPS = {
    'stock_only': STOCK_FEATURES,
    'stock_plus_spy_qqq': MARKET_RETURNS,
    'stock_plus_spy_qqq_vix': FEATURES,
}


def _score_pipeline(model, groups, features: tuple[str, ...], direction: str,
                    horizon: int, label_name: str) -> pd.DataFrame:
    tr=groups['train'];val=groups['validation']
    model.fit(tr[list(features)], tr[label_name].astype(int))
    val_p = model.predict_proba(val[list(features)])[:,1]
    threshold = best_threshold(val[label_name].astype(int), val_p)
    rows=[]
    for name, frame in groups.items():
        y=frame[label_name].astype(int).to_numpy()
        prob=val_p if name=='validation' else model.predict_proba(frame[list(features)])[:,1]
        rows.append({'split':name, 'direction':direction, 'horizon':horizon,
                     'threshold':threshold, **score_predictions(y,prob,threshold)})
    return pd.DataFrame(rows)


def run_ablation_pca(panel: pd.DataFrame, root: Path = ROOT, horizon: int = 30):
    """Hold observations, split boundaries, and thresholds policy constant."""
    rows=[];importance=[];pcs=[]
    for direction in ('up','down'):
        groups=split_task(panel, direction, horizon)
        for name in NAMES:
            for group_name,feature_names in GROUPS.items():
                result=_score_pipeline(make_model(name),groups,feature_names,direction,horizon,f'label_{horizon}')
                result['model']=name;result['variant']=group_name
                rows.append(result)
                if group_name=='stock_plus_spy_qqq_vix' and name=='random_forest':
                    rf=make_model('random_forest');rf.fit(groups['train'][list(FEATURES)],groups['train'][f'label_{horizon}'].astype(int))
                    for feat,imp in zip(FEATURES,rf.named_steps['model'].feature_importances_):
                        importance.append({'direction':direction,'feature':feat,'importance':float(imp)})
            # PCA: fixed at five components, fitted solely on training observations.
            n_components=5
            pca=Pipeline([('imputer',SimpleImputer(strategy='median')),
                          ('scaler',StandardScaler()),
                          ('pca',PCA(n_components=n_components, random_state=SEED)),
                          ('model',make_model(name).named_steps['model'])])
            result=_score_pipeline(pca,groups,FEATURES,direction,horizon,f'label_{horizon}')
            model_path=root/'artifacts'/'supplementary_models'/f'pca5_{name}_{direction}_{horizon}.joblib'
            model_path.parent.mkdir(parents=True,exist_ok=True)
            dump(pca,model_path)
            result['model']=name;result['variant']='pca_5_components'
            rows.append(result)
            if name=='logistic_regression':
                fitted=pca.named_steps['pca']
                for i,ratio in enumerate(fitted.explained_variance_ratio_,1):
                    pcs.append({'direction':direction,'component':i,'explained_variance_ratio':float(ratio),
                                'cumulative_explained_variance':float(fitted.explained_variance_ratio_[:i].sum())})
            test_ap=result.loc[result['split']=='test','average_precision'].iloc[0]
            print(f'  exp2 {name:20s} {direction}: PCA5 AP={test_ap:.3f}',flush=True)
    out=root/'outputs'/'tables';out.mkdir(parents=True,exist_ok=True)
    result=pd.concat(rows,ignore_index=True)
    result.to_csv(out/'exp2_ablation_pca.csv',index=False,float_format='%.8g')
    pd.DataFrame(importance).to_csv(out/'exp2_forest_importance.csv',index=False,float_format='%.8g')
    pd.DataFrame(pcs).to_csv(out/'exp2_pca_explained_variance.csv',index=False,float_format='%.8g')
    return result


def run_kmeans(panel: pd.DataFrame, root:Path = ROOT, clusters: int = 3) -> pd.DataFrame:
    """Unsupervised support for Experiment 2; NO labels during K-Means fitting.

    PCA visualization is trained on pre-2023 observations only. Clusters
    describe similarity; their reversal frequencies are NOT forecasts.
    """
    train=panel.loc[panel.date.lt(TRAIN_END)].copy()
    test=panel.loc[panel.date.ge(TEST_START)].copy()
    imputer=SimpleImputer(strategy='median')
    scaler=StandardScaler()
    x_train=scaler.fit_transform(imputer.fit_transform(train[list(FEATURES)]))
    x_test=scaler.transform(imputer.transform(test[list(FEATURES)]))
    model=KMeans(n_clusters=clusters,random_state=SEED,n_init=10).fit(x_train)
    test['cluster']=model.predict(x_test)
    projected=PCA(n_components=2,random_state=SEED).fit(x_train)
    supporting=root/'artifacts'/'supplementary_models'
    supporting.mkdir(parents=True,exist_ok=True)
    dump({'imputer': imputer,'scaler': scaler,'kmeans': model,'visual_pca': projected}, supporting/'kmeans_pipeline.joblib')
    coords=projected.transform(x_test)
    test['pc1']=coords[:,0];test['pc2']=coords[:,1]
    # Report silhouette on a reproducible TRAINING subset; never select k using test labels.
    rng=np.random.default_rng(SEED)
    ids=rng.choice(len(x_train),size=min(800,len(x_train)),replace=False)
    silhouettes=[]
    for k in [2,3,4,5]:
        km=KMeans(n_clusters=k,random_state=SEED,n_init=10).fit(x_train)
        silhouettes.append({'k':k,'train_sample_silhouette':float(silhouette_score(x_train[ids],km.predict(x_train[ids]))),
                            'selected_for_visualization':bool(k==clusters)})
    profile = []
    for direction in ['up','down']:
        data=test.loc[test.direction.eq(direction)&test['label_30'].notna()].copy()
        for label,frame in data.groupby('cluster'):
            profile.append({'direction':direction,'cluster':int(label),'n':len(frame),
                            'events':int(frame['label_30'].sum()),'event_rate':float(frame['label_30'].mean()),
                            'mean_vix':float(frame.vix.mean()),'mean_mom20':float(frame.mom20.mean()),
                            'mean_volatility20':float(frame.volatility20.mean())})
    out=root/'outputs'/'tables';out.mkdir(parents=True,exist_ok=True)
    test[['date','Ticker','direction','cluster','pc1','pc2','vix','mom20','label_30']].to_csv(out/'exp2_kmeans_test_assignments.csv',index=False,float_format='%.8g')
    pd.DataFrame(silhouettes).to_csv(out/'exp2_kmeans_silhouette.csv',index=False,float_format='%.8g')
    profile_frame=pd.DataFrame(profile)
    profile_frame.to_csv(out/'exp2_kmeans_cluster_profiles.csv',index=False,float_format='%.8g')
    return profile_frame


def run_generalization(panel:pd.DataFrame, metrics:pd.DataFrame,
                       predictions:pd.DataFrame,root:Path=ROOT) -> pd.DataFrame:
    """Experiment 3: split gaps, forest complexity and stock/year robustness."""
    out=root/'outputs'/'tables';out.mkdir(parents=True,exist_ok=True)
    piv=metrics.pivot_table(index=['model','direction','horizon'],columns='split',values='average_precision').reset_index()
    piv['train_val_ap_gap']=piv['train']-piv['validation']
    piv['val_test_ap_gap']=piv['validation']-piv['test']
    piv.to_csv(out/'exp3_generalization_gaps.csv',index=False,float_format='%.8g')
    rows=[]
    for direction in ('up','down'):
        for complexity in ('simple','regular','complex'):
            metric,_,_=evaluate_one(panel,'random_forest',direction,30,complexity=complexity)
            metric['configuration']=complexity
            rows.append(metric)
            tr=metric.loc[metric.split=='train','average_precision'].iloc[0]
            va=metric.loc[metric.split=='validation','average_precision'].iloc[0]
            print(f'  exp3 forest {complexity:7s} {direction}: train/val AP {tr:.3f}/{va:.3f}',flush=True)
    complexity_metrics=pd.concat(rows,ignore_index=True)
    complexity_metrics.to_csv(out/'exp3_forest_complexity.csv',index=False,float_format='%.8g')
    # Analyze test predictions by stock and by year. These are NOT independent trades.
    records=[]
    pred=predictions.copy();pred['date']=pd.to_datetime(pred['date']);pred['year']=pred['date'].dt.year
    for kind, cols in [('stock',['Ticker']),('year',['year'])]:
        for keys, subset in pred.groupby(['model','direction','horizon']+cols):
            vals=keys if isinstance(keys,tuple) else (keys,)
            metrics_one=score_predictions(subset.actual.to_numpy(),subset.probability.to_numpy(),float(subset.threshold.iloc[0]))
            records.append({'group_type':kind,'model':vals[0],'direction':vals[1],'horizon':vals[2],
                            'group':str(vals[3]),**metrics_one})
    pd.DataFrame(records).to_csv(out/'exp3_per_stock_year.csv',index=False,float_format='%.8g')
    return piv
