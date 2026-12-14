"""Research figures saved as PNG and PDF with a headless Matplotlib backend."""
from __future__ import annotations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (precision_recall_curve, roc_curve, confusion_matrix,
                             precision_score,recall_score)
from .data import ROOT, FEATURES
from .models import NAMES

plt.rcParams.update({'figure.dpi':120,'savefig.dpi':155,'font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False})
COLORS = {'logistic_regression':'#2366a4','random_forest':'#c46b2c'}

def finish(fig, root:Path, stem:str, caption:str, manifest:list):
    folder=root/'outputs'/'figures';folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/f'{stem}.png',bbox_inches='tight',facecolor='white')
    fig.savefig(folder/f'{stem}.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)
    manifest.append({'figure':stem,'caption':caption,'files':f'{stem}.png, {stem}.pdf'})

def run_figures(root:Path=ROOT)->pd.DataFrame:
    """Consume computed CSV tables; never fit models during plotting."""
    tab=root/'outputs'/'tables';panel=pd.read_csv(root/'data'/'processed'/'panel.csv',parse_dates=['date'])
    metrics=pd.read_csv(tab/'exp1_model_metrics.csv')
    predictions=pd.read_csv(tab/'exp1_test_predictions.csv',parse_dates=['date'])
    ablation=pd.read_csv(tab/'exp2_ablation_pca.csv')
    importance=pd.read_csv(tab/'exp2_forest_importance.csv')
    pcs=pd.read_csv(tab/'exp2_pca_explained_variance.csv')
    cluster=pd.read_csv(tab/'exp2_kmeans_test_assignments.csv')
    profiles=pd.read_csv(tab/'exp2_kmeans_cluster_profiles.csv')
    gaps=pd.read_csv(tab/'exp3_generalization_gaps.csv')
    complexity=pd.read_csv(tab/'exp3_forest_complexity.csv')
    yearly=pd.read_csv(tab/'exp3_per_stock_year.csv')
    manifest=[]
    # EXP 1 - precision/recall and ROC separately for upward/downward 30 days
    for direction in ('up','down'):
        sub=predictions.loc[(predictions.direction==direction)&(predictions.horizon==30)]
        for kind in ('precision_recall','roc'):
            fig,ax=plt.subplots(figsize=(6.8,4.6))
            for model in NAMES:
                s=sub.loc[sub.model==model]
                if kind=='precision_recall':
                    a,b,_=precision_recall_curve(s.actual,s.probability)
                    x,y=b,a
                    ax.axhline(s.actual.mean(),color='#888',lw=1,ls='--',label='Event-rate baseline' if model==NAMES[0] else None)
                    ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1))
                else:
                    x,y,_=roc_curve(s.actual,s.probability)
                    ax.set(xlabel='False-positive rate',ylabel='True-positive rate',xlim=(0,1),ylim=(0,1))
                ax.plot(x,y,color=COLORS[model],label=model.replace('_',' ').title(),lw=2)
            if kind=='roc':ax.plot([0,1],[0,1],color='#888',ls='--',label='Chance')
            ax.set_title(f'Experiment 1: {kind.replace("_"," ").title()} — {direction} (30 days)')
            ax.legend(fontsize=8);ax.grid(alpha=.18)
            finish(fig,root,f'exp1_{kind}_{direction}_30',f'{kind} on held-out 2025–26 {direction} reversal observations.',manifest)
        # Confusion matrix counts by model, displayed in two side-by-side panels.
        fig,axes=plt.subplots(1,2,figsize=(9,4))
        for ax,name in zip(axes,NAMES):
            s=sub.loc[sub.model==name]
            mat=confusion_matrix(s.actual,s.prediction,labels=[0,1])
            ax.imshow(mat,cmap='Blues',vmin=0)
            for (i,j),value in np.ndenumerate(mat):ax.text(j,i,str(value),ha='center',va='center',fontsize=13)
            ax.set(xticks=[0,1],xticklabels=['No event','Event'],yticks=[0,1],
                   yticklabels=['No event','Event'],xlabel='Predicted',ylabel='Actual',
                   title=name.replace('_',' ').title())
        fig.suptitle(f'Experiment 1: Confusion matrices — {direction} 30-day reversal')
        finish(fig,root,f'exp1_confusion_{direction}_30',f'TN, FP, FN and TP at validation-selected thresholds for {direction} reversals.',manifest)
        # Decision thresholds: vary on test data only for visualization, do NOT choose a new threshold.
        fig,ax=plt.subplots(figsize=(6.8,4.6))
        for name in NAMES:
            s=sub.loc[sub.model==name]
            xs=np.arange(.05,.951,.025)
            ys=[precision_score(s.actual,s.probability>=t,zero_division=0) for t in xs]
            ax.plot(xs,ys,label=name.replace('_',' ').title(),color=COLORS[name],lw=2)
            ax.axvline(float(s.threshold.iloc[0]),color=COLORS[name],ls=':',alpha=.6)
        ax.set(title=f'Experiment 1: Precision vs threshold — {direction}',xlabel='Decision threshold',ylabel='Precision (test; diagnostic only)',ylim=(0,1))
        ax.legend();ax.grid(alpha=.2)
        finish(fig,root,f'exp1_threshold_{direction}_30','Descriptive test-set precision by cutoff; dotted lines are validation-selected thresholds.',manifest)
    # exp1 horizon AP
    test=metrics.loc[metrics.split=='test'].copy()
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
    for ax,direction in zip(axes,('up','down')):
        data=test.loc[test.direction==direction]
        for model in NAMES:
            s=data.loc[data.model==model].sort_values('horizon')
            ax.plot(s.horizon,s.average_precision,marker='o',lw=2,color=COLORS[model],label=model.replace('_',' ').title())
        base=data.loc[data.model==NAMES[0]].sort_values('horizon')
        ax.plot(base.horizon,base.event_rate,color='#888',ls='--',marker='.',label='Event-rate baseline')
        ax.set(xlabel='Forecast horizon (trading days)',ylabel='Test average precision',title=f'{direction.title()} reversals',xticks=[10,20,30,60]);ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Experiment 1: Held-out AP across prediction horizons')
    finish(fig,root,'exp1_ap_horizons','Average precision and prevalence baselines by model, direction and horizon.',manifest)
    # exp1 real observed example, not simulated
    fig,ax=plt.subplots(figsize=(8,4.5))
    stock=panel.loc[panel.Ticker=='NVDA'].sort_values('date').tail(300)
    ax.plot(stock.date,stock.adj_close,color='#2366a4',lw=1.8)
    ax.set(title='Experiment 1: NVIDIA adjusted close — last 300 available sessions',xlabel='Trading date',ylabel='Adjusted close (USD)');ax.grid(alpha=.18)
    finish(fig,root,'exp1_stock_history','Observed adjusted closing price for the final 300 sessions of NVIDIA data.',manifest)
    # exp1 top-decile holdout event rate by direction
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    summary=[]
    for ax,direction in zip(axes,('up','down')):
        s=predictions.loc[(predictions.direction==direction)&(predictions.horizon==30)&(predictions.model=='logistic_regression')]
        top=s.nlargest(max(1,int(np.ceil(.10*len(s)))),'probability')
        values=[s.actual.mean(),top.actual.mean()]
        ax.bar(['All eligible','Top 10% scores'],values,color=['#8c8c8c','#2366a4'])
        ax.set(ylim=(0,1),ylabel='Observed event fraction',title=f'{direction.title()} reversal')
        for i,v in enumerate(values):ax.text(i,v+.025,f'{v:.1%}',ha='center')
        summary.append({'direction':direction,'all_n':len(s),'all_events':int(s.actual.sum()),
                        'top_n':len(top),'top_events':int(top.actual.sum()),'all_rate':values[0],'top_rate':values[1]})
    fig.suptitle('Experiment 1: Concentration of reversals in highest model scores')
    finish(fig,root,'exp1_top_decile','Same-stock adjacent dates may overlap; top-decile event rates are NOT independent trading success rates.',manifest)
    pd.DataFrame(summary).to_csv(tab/'exp1_top_decile.csv',index=False,float_format='%.8g')
    # EXP 2 - ablation and PCA
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
    labels=['stock_only','stock_plus_spy_qqq','stock_plus_spy_qqq_vix']
    for ax,direction in zip(axes,('up','down')):
        data=ablation.loc[(ablation.split=='test')&(ablation.direction==direction)]
        xpos=np.arange(3)
        for j,name in enumerate(NAMES):
            vals=[float(data.loc[(data.model==name)&(data.variant==v),'average_precision'].iloc[0]) for v in labels]
            ax.bar(xpos+(.35*j-.175),vals,.34,color=COLORS[name],label=name.replace('_',' ').title())
        ax.set(xticks=xpos,xticklabels=['Stock only','+SPY / QQQ','+VIX'],ylabel='Held-out average precision',title=f'{direction.title()} reversal',ylim=(0,1))
        ax.legend(fontsize=8)
    fig.suptitle('Experiment 2: Public-market feature ablation (matched observations)')
    finish(fig,root,'exp2_feature_ablation','Stock features versus additional public benchmarks and VIX, holding observations fixed.',manifest)
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
    for ax,direction in zip(axes,('up','down')):
        s=ablation.loc[(ablation.split=='test')&(ablation.direction==direction)&(ablation.model=='logistic_regression')]
        vals=[float(s.loc[s.variant==v,'average_precision'].iloc[0]) for v in ('stock_plus_spy_qqq_vix','pca_5_components')]
        ax.bar(['10 original features','5 PCA components'],vals,color=['#2366a4','#c46b2c'])
        for i,x in enumerate(vals):ax.text(i,x+.018,f'{x:.3f}',ha='center')
        ax.set(title=f'{direction.title()} reversal',ylabel='Average precision',ylim=(0,1))
    fig.suptitle('Experiment 2: Does PCA retain useful predictive information?')
    finish(fig,root,'exp2_pca_performance','Five principal components versus 10 original inputs; same training/validation/test dates.',manifest)
    fig,ax=plt.subplots(figsize=(7.2,4.5))
    for direction in ('up','down'):
        s=pcs.loc[pcs.direction==direction].sort_values('component')
        ax.plot(s.component,s.cumulative_explained_variance,marker='o',lw=2,label=direction.title())
    ax.set(xlabel='Number of components',ylabel='Cumulative explained variance',title='Experiment 2: PCA retained variance',xticks=[1,2,3,4,5],ylim=(0,1))
    ax.legend();ax.grid(alpha=.18)
    finish(fig,root,'exp2_pca_variance','Variance retained is not equivalent to predictive information retained.',manifest)
    # RandomForest importance: one panel per target direction.
    fig,axes=plt.subplots(1,2,figsize=(12,5.0))
    for ax,direction in zip(axes,('up','down')):
        data=importance.loc[importance.direction==direction].sort_values('importance')
        ax.barh(data.feature,data.importance,color='#2366a4')
        ax.set(xlabel='Mean decrease in impurity (not causal)',title=f'{direction.title()} reversal')
    fig.suptitle('Experiment 2: Random Forest feature importance')
    finish(fig,root,'exp2_forest_importance','Impurity-based importance is descriptive and can be biased by correlated inputs.',manifest)
    s=panel[list(FEATURES)].corr(numeric_only=True)
    fig,ax=plt.subplots(figsize=(8,6))
    im=ax.imshow(s,cmap='coolwarm',vmin=-1,vmax=1)
    ax.set(xticks=range(len(FEATURES)),yticks=range(len(FEATURES)),
           xticklabels=FEATURES,yticklabels=FEATURES,title='Experiment 2: Market feature correlations')
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
    fig.colorbar(im,ax=ax,label='Pearson correlation')
    finish(fig,root,'exp2_feature_correlations','Pearson correlations over all stock-day rows; exploratory visualization, not model selection.',manifest)
    # KMeans PCA projection: exploratory and descriptive only.
    c=cluster.sample(n=min(2200,len(cluster)),random_state=42)
    fig,ax=plt.subplots(figsize=(7.4,5))
    for num in sorted(c.cluster.unique()):
        q=c.loc[c.cluster==num]
        ax.scatter(q.pc1,q.pc2,s=8,alpha=.32,label=f'Cluster {int(num)}')
    ax.set(xlabel='PC1 (training-fitted)',ylabel='PC2 (training-fitted)',
           title='Experiment 2: K-Means grouping of market observations')
    ax.legend();ax.grid(alpha=.15)
    finish(fig,root,'exp2_kmeans_pca_scatter','Clusters are descriptive; K-Means did not use reversal labels.',manifest)
    fig,ax=plt.subplots(figsize=(7,4))
    x=np.arange(profiles.cluster.nunique())
    for j,direction in enumerate(('up','down')):
        s=profiles.loc[profiles.direction==direction].set_index('cluster').reindex(x)
        ax.bar(x+(.37*j-.185),s.event_rate,.36,label=direction.title())
    ax.set(xticks=x,xticklabels=[str(int(i)) for i in x],xlabel='K-Means cluster',
           ylabel='Observed 30-day reversal rate',title='Experiment 2: Reversal frequency across clusters',ylim=(0,1))
    ax.legend()
    finish(fig,root,'exp2_kmeans_reversal_rates','Descriptive conditional event rates; clusters are not supervised reversal predictors.',manifest)
    # EXP 3 - generalization + complexity + by year
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    for ax,direction in zip(axes,('up','down')):
        s=metrics.loc[(metrics.direction==direction)&(metrics.horizon==30)]
        x=np.arange(3)
        for m in NAMES:
            r=s.loc[s.model==m].set_index('split').reindex(['train','validation','test'])
            ax.plot(x,r.average_precision,marker='o',lw=2,color=COLORS[m],label=m.replace('_',' ').title())
        ax.set(xticks=x,xticklabels=['Train','Validation','Test'],title=f'{direction.title()} reversals',ylabel='Average precision',ylim=(0,1))
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Experiment 3: Generalization across chronological data splits')
    finish(fig,root,'exp3_train_validation_test','Training AP may be optimistic; compare it with validation and genuinely held-out test AP.',manifest)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
    for ax,direction in zip(axes,('up','down')):
        s=complexity.loc[(complexity.direction==direction)&(complexity.split.isin(['train','validation','test']))]
        for split,style in [('train','-'),('validation','--'),('test',':')]:
            r=s.loc[s.split==split].set_index('configuration').reindex(['simple','regular','complex'])
            ax.plot(range(3),r.average_precision,style,marker='o',lw=2,label=split.title())
        ax.set(xticks=range(3),xticklabels=['Constrained','Moderate','Unconstrained'],title=f'{direction.title()} reversal',ylabel='Average precision',ylim=(0,1))
        ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Experiment 3: Tree complexity versus generalization')
    finish(fig,root,'exp3_forest_complexity','Unconstrained forests may fit training data well while generalizing less effectively.',manifest)
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
    for ax,direction in zip(axes,('up','down')):
        s=yearly.loc[(yearly.group_type=='year')&(yearly.horizon==30)&(yearly.direction==direction)]
        for m in NAMES:
            x=s.loc[s.model==m].sort_values('group')
            ax.plot(x.group,x.average_precision,marker='o',lw=2,color=COLORS[m],label=m.replace('_',' ').title())
        ax.set(xlabel='Held-out calendar year',ylabel='Average precision',title=f'{direction.title()} reversal',ylim=(0,1))
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Experiment 3: Performance across unseen market years')
    finish(fig,root,'exp3_test_by_year','Sample sizes differ by year; future-label windows must be complete.',manifest)
    m=pd.DataFrame(manifest)
    m.to_csv(tab/'FIGURE_MANIFEST.csv',index=False)
    print(f'  Saved {len(m)} figures × PNG/PDF = {len(m)*2} files',flush=True)
    return m
