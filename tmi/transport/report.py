"""Pair patients across arms and seeds. No scoring is used for fitting."""
from functools import lru_cache
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.special import expit
from .train import seeds, b, all_modes, filename
from .pages import P,manifest
from .audit import write
from count_study.select import read
from count_study.report import threshold
from sampling_stats import W,adjust,interval

arms = all_modes+['clinical']


@lru_cache(None)
def arrays(protocol,m):
    return np.load(P/f'{protocol}_{m}.npy').astype(float)


@lru_cache(None)
def inner(m,c,j):
    ids,fs = [],[]
    for h in b.centers:
        if c == h:
            continue
        if m in ('R4','Total','Drop','clinical'):
            idx,z,o = read('R4' if m=='clinical' else m,c,h,seeds[j])
            if m=='clinical':
                z=o
        else:
            with np.load(filename('internal',c,h,seeds[j],m)) as a:
                idx=np.flatnonzero(b.groups==h)
                k=np.searchsorted(a['ids'],idx)
                np.testing.assert_array_equal(a['ids'][k],idx)
                z=a['f'][k]
        assert (b.groups[idx]==h).all()
        ids.append(idx)
        fs.append(z)
    ids = np.concatenate(ids)
    np.testing.assert_array_equal(np.sort(ids),np.flatnonzero(b.groups!=c))
    return ids,np.concatenate(fs)


def sample(y,i):
    r = np.random.default_rng(8173+i)
    w = np.zeros((10001,len(y)),np.int16)
    w[0,:]=1
    for k in (0,1):
        u = np.where(y==k)[0]
        assert len(u)>0
        w[1:,u]=r.multinomial(len(u),np.ones(len(u))/len(u),size=10000)
    return w


@lru_cache(None)
def cuts(external,c,m,j):
    if external:
        idx=np.concatenate([np.flatnonzero(b.groups==h) for h in b.centers])
        f=arrays('common',m)[j,idx]
    else:
        idx,f=inner(m,c,j)
    w=np.column_stack([W[h] for h in b.centers if external or h!=c]).astype(np.int16)
    np.testing.assert_array_equal(idx,np.concatenate(
        [np.flatnonzero(b.groups==h) for h in b.centers if external or h!=c]))
    w=np.vstack((np.ones(len(idx),np.int16),w))
    th=threshold(f,b.y[idx],w)
    assert (f[b.y[idx]==1]>=th[0]).mean()>=.90
    return th


def scalar(y,f,t):
    p=expit(f)
    k=y==1
    bins=np.minimum((10*p).astype(int),9)
    return dict(auc=roc_auc_score(y,f),ap=average_precision_score(y,f),
                nll=np.logaddexp(0,(1-2*y)*f).mean(),brier=((p-y)**2).mean(),
                ece=abs(np.bincount(bins,weights=p-y)).sum()/len(y),
                se=(f[k]>=t).mean(),sp=(f[~k]<t).mean(),gap=f[k].mean()-f[~k].mean(),
                midpoint=.5*(f[k].mean()+f[~k].mean()))


def bootstrap(w,y,z,ts):
    k=y==1
    x=w[:,k].astype(float)
    q=w[:,~k].astype(float)
    delta=z[:,k,None]-z[:,None,~k]
    wins=(delta>0)+.5*(delta==0)
    auc=((x @ wins.mean(0))*q).sum(1)/(k.sum()*(~k).sum())
    nll=w@np.logaddexp(0,(1-2*y)*z).mean(0)/len(y)
    brier=w@((expit(z)-y)**2).mean(0)/len(y)
    se=np.mean([(x*(v[k]>=t[:,None])).sum(1)/k.sum() for v,t in zip(z,ts)],axis=0)
    sp=np.mean([(q*(v[~k]<t[:,None])).sum(1)/(~k).sum() for v,t in zip(z,ts)],axis=0)
    return dict(auc=auc,nll=nll,brier=brier,se=se,sp=sp)


def pressure(y,z,t):
    # A frozen upstream log-odds intercept perturbation. No reassignment of labels.
    a=[]
    for shift in (-.5,.5):
        f=z+shift
        a.append((np.logaddexp(0,(1-2*y)*f).mean(),
                  np.mean((z>=t)!=(f>=t)),np.mean(f[y==1]>=t),np.mean(f[y==0]<t)))
    return dict(worst_nll=max(a[0][0],a[1][0]),flip_neg=a[0][1],flip_pos=a[1][1],
                se_neg=a[0][2],sp_neg=a[0][3],se_pos=a[1][2],sp_pos=a[1][3])


def main(protocol):
    assert protocol in ('internal','external')
    ext=protocol=='external'
    if ext:
        rows=manifest()
        Y=np.array([int(r['y']) for r in rows])
        g=np.array([r['center'] for r in rows])
        masks=dict(np.load(P/'subsets.npz'))
    else:
        g,Y=b.groups,b.y
    assert set(Y)=={0,1}
    detail,thresholds,stress,subset,calcs,ci=[],[],[],[],{},[]
    for j,c in enumerate(sorted(set(g))):
        sel=g==c
        idx=np.flatnonzero(sel)
        y=Y[sel]
        w=sample(y,j) if ext else np.vstack([np.ones(len(y)),W[c]]).astype(np.int16)
        assert (w[:,y==1].sum(1)==y.sum()).all() and (w.sum(1)==len(y)).all()
        base=arrays(protocol,'clinical')[:,idx]
        for m in arms:
            f=arrays(protocol,m)[:,idx]
            ts=[cuts(ext,None if ext else c,m,r) for r in range(3)]
            assert np.isfinite(f).all() and f.shape==(3,len(y))
            for jseed,s in enumerate(seeds):
                z=f[jseed]
                t=ts[jseed][0]
                common=dict(center=c,method=m,seed=s)
                thresholds.append(dict(**common,cut=t,low=np.quantile(ts[jseed][1:],.025),
                                       high=np.quantile(ts[jseed][1:],.975)))
                q=scalar(y,z,t)
                d=z-base[jseed]
                detail.append(dict(**common,**q,oct_sd=d.std(),
                                   oct_mid=.5*(d[y==1].mean()+d[y==0].mean())))
                stress.append(dict(**common,**pressure(y,z,t)))
                if ext:
                    for name in ('full120','full60','complete12'):
                        mask=masks[name][sel]
                        if len(np.unique(y[mask]))==2:
                            subset.append(dict(**common,subset=name,n=int(mask.sum()),
                                               **scalar(y[mask],z[mask],t)))
            calcs.setdefault(m,[]).append(bootstrap(w,y,f,ts))
        print(time.strftime('%T'),protocol,c,'done',flush=True)
    df=pd.DataFrame(detail)
    assert not df.duplicated(['center','method','seed']).any()
    means=df.groupby(['method','center']).mean().drop(columns='seed')
    total=means.groupby(level=0).mean()
    for k in ('auc','se','sp'):
        total['worst_'+k]=means.groupby(level=0)[k].min()
    if not ext:
        prev=pd.read_csv('results/count_v1/summary.csv').set_index('method')
        for m in ['R4','Total','Drop']:
            for k in ['auc','se','sp','nll','brier']:
                assert abs(prev.loc[m,k]-total.loc[m,k])<1e-7
    scores={}
    for m,group in calcs.items():
        scores[m]={}
        for metric in group[0]:
            x=np.mean([part[metric] for part in group],axis=0)
            assert abs(total.loc[m,metric]-x[0])<1e-8,(m,metric,x[0])
            scores[m][metric]=x
            ci.append(dict(method=m,metric=metric,value=x[0],low=np.quantile(x[1:],.025),
                           high=np.quantile(x[1:],.975)))
    pairs=[]
    for ref in [v for v in arms if v!='Bound']:
        for k in scores[ref]:
            family='descriptive'
            if k=='nll' and ref in ('Total','R4'):
                family='transfer' if ext else 'efficacy'
            if not ext and k=='nll' and ref in ('Uniform','Shuffle','Linear'):
                family='mechanism'
            x=scores['Bound'][k]-scores[ref][k]
            pairs.append(dict(family=family,method='Bound',ref=ref,metric=k,diff=x[0],
                              **interval(x[1:])))
    pair=pd.concat([adjust(u) for _,u in pd.DataFrame(pairs).groupby('family')])
    for name,tab in [('detail',df),('centers',means.reset_index()),('summary',total.reset_index()),
                     ('ci',pd.DataFrame(ci)),('paired',pair),('thresholds',pd.DataFrame(thresholds)),
                     ('stress',pd.DataFrame(stress))]:
        write(tab,protocol+'_'+name)
    if ext:
        write(pd.DataFrame(subset),'external_subsets')
    print(total[['auc','nll','se','sp','worst_se']].round(5))
    print(pair.query("family!='descriptive' or (metric=='auc' and ref=='R4')").round(6))
    (P/(protocol+'_report.ok')).touch()


if __name__=='__main__':
    main(sys.argv[1])
