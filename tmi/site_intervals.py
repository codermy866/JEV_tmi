"""Supplemental descriptive percentile intervals using the protocol's paired draws."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
import site_budget as s
import structured_base as base


def counts(y):
    rng=np.random.default_rng(721+len(y))
    w=np.zeros((2000,len(y)))
    for label in [1,0]:
        j=np.flatnonzero(y==label)
        w[:,j]=rng.multinomial(len(j),np.ones(len(j))/len(j),size=len(w))
    return w


def metrics(y,w,b,r):
    # Weighted AP and AUROC treat tied scores as one threshold.
    z=b+r[0]
    idx=np.argsort(-z)
    ends=np.r_[z[idx][:-1]!=z[idx][1:],True]
    pos=np.cumsum(w[:,idx]*y[idx],axis=1)[:,ends]
    total=np.cumsum(w[:,idx],axis=1)[:,ends]
    neg=total-pos
    dp=np.diff(pos,axis=1,prepend=0)
    dn=np.diff(neg,axis=1,prepend=0)
    ap=(dp*np.divide(pos,total,out=np.zeros_like(pos),where=total>0)).sum(1)/sum(y)
    auc=((pos-.5*dp)*dn).sum(1)/(sum(y)*sum(1-y))
    p=w/len(y)
    sd=np.sqrt(np.maximum(0,p@(r[0]**2)-(p@r[0])**2))
    delta=r[11:]-r[0]
    rms=np.sqrt(p@(delta**2).mean(0))
    rel=np.divide(rms,sd,out=np.full_like(sd,np.nan),where=sd>1e-8)
    flip=p@((r[11:]+b>=0)!=(z>=0)).mean(0)
    ll=p@np.logaddexp(0,(1-2*y)*z)
    half=p@np.logaddexp(0,(1-2*y)*(r[11:]+b)).mean(0)
    return dict(auc=auc,ap=ap,brier=p@((expit(z)-y)**2),nll=ll,
                excess=ll-p@np.logaddexp(0,(1-2*y)*b),oct_sd=sd,
                half_flip=flip,half_relative=rel,half_nll=half,half_rms=rms,half_penalty=half-ll)


def mean(arr):
    arr=np.asarray(arr)
    if np.isnan(arr).all():
        return arr[0]
    return np.nanmean(arr,axis=0)


def intervals():
    summary=pd.read_csv(s.OUT/'summary.csv',index_col='method')
    # Extra paired diagnostics distinguish clean performance from sampling cost.
    extra=[]
    for row in pd.read_csv(s.OUT/'detail.csv').itertuples():
        rms=row.oct_sd*row.half_relative if row.oct_sd>1e-8 else 0.
        extra.append([row.method,row.center,rms,row.half_nll-row.nll])
    extra=pd.DataFrame(extra,columns=['method','center','half_rms','half_penalty'])
    summary=summary.join(extra.groupby(['method','center']).mean().groupby(level=0).mean())
    stats={}
    for name in summary.index:
        centers=[]
        for c in base.centers:
            plan=json.loads((s.ROOT/f'{c}.json').read_text())
            seeds=[]
            for seed in s.SEEDS:
                m,p=name.rsplit('_',1) if name!='prior' else ('fullvar','raw')
                y,b,r=s.read(base,c,'outer',seed,m)
                alpha=plan['alpha'][f'{m}_{seed}'][s.POLICIES.index(p)] if name!='prior' else 0.
                seeds.append(metrics(y.astype(float),counts(y),b,r*alpha))
            centers.append({k:mean([v[k] for v in seeds]) for k in seeds[0]})
        d={k:mean([v[k] for v in centers]) for k in centers[0]}
        d['worst_auc']=np.min([v['auc'] for v in centers],axis=0)
        d['worst_excess']=np.max([v['excess'] for v in centers],axis=0)
        stats[name]=d
    rows=[]
    for m,d in stats.items():
        for k,v in d.items():
            if np.isfinite(v).all():
                rows.append([m,k,summary.loc[m,k],*np.quantile(v,[.025,.975])])
    pd.DataFrame(rows,columns=['method','metric','estimate','low','high']).to_csv(s.OUT/'intervals.csv',index=False)
    primary=pd.read_csv(s.OUT/'paired.csv')
    for row in primary.itertuples():
        d=stats[row.method][row.metric]-stats[row.ref][row.metric]
        np.testing.assert_allclose(np.quantile(d,[.025,.975]),[row.low,row.high],atol=1e-10)
    pairs=[(m+'_raw','fullvar_raw') for m in ('uniform','uniform_reg','exact')]+[
        ('site_raw','ABMIL_raw'),('exact_raw','site_raw'),('exact_raw','regroup_raw'),
        ('exact_raw','mc_raw'),('exact_guard','fullvar_raw'),
        ('exact_guard','exact_raw'),('fullvar_guard','fullvar_raw')]
    pairs+=[(m+'_guard',m+'_avg') for m in ('fullvar','exact')]
    pairs+=[('exact_matched',m+'_matched') for m in ('uniform_reg','site','mc','regroup')]+[('exact_matched','fullvar_raw')]
    rows=[]
    for m,ref in pairs:
        for k,v in stats[m].items():
            d=v-stats[ref][k]
            if np.isfinite(d).all():
                rows.append([m,ref,k,summary.loc[m,k]-summary.loc[ref,k],*np.quantile(d,[.025,.975])])
    pd.DataFrame(rows,columns=['method','ref','metric','delta','low','high']).to_csv(s.OUT/'descriptive_deltas.csv',index=False)


def timeline():
    df=pd.read_csv(s.ROOT/'gpu.csv',names=['time','gpu','util','MiB','watts'],skipinitialspace=True)
    df['minute_CST']=pd.to_datetime(df.time).dt.floor('min')
    df.groupby(['minute_CST','gpu']).agg(samples=('util','size'),mean_util_pct=('util','mean'),
        peak_util_pct=('util','max'),peak_MiB=('MiB','max'),mean_W=('watts','mean')).round(2).to_csv(s.OUT/'gpu_timeline.csv')


if __name__=='__main__':
    intervals()
    timeline()
