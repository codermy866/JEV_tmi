"""2000 patient bootstrap intervals for all base panels. Shared draws over methods and seeds."""
import numpy as np
import pandas as pd
from scipy.special import expit
from native_stats import out,read,b
from site_intervals import counts

def draw(y,z,w):
    idx=np.argsort(-z)
    pos=y[idx]
    keep=np.r_[z[idx][:-1]!=z[idx][1:],True]
    a=np.cumsum(w[:,idx]*pos,axis=1)[:,keep]
    total=np.cumsum(w[:,idx],axis=1)[:,keep]
    neg=total-a
    da=np.diff(a,axis=1,prepend=0)
    dn=np.diff(neg,axis=1,prepend=0)
    ap=(da*np.divide(a,total,out=np.zeros_like(a),where=total>0)).sum(1)/sum(y)
    auc=((a-.5*da)*dn).sum(1)/(sum(y)*sum(1-y))
    p=expit(z)
    tp=w@(y*(p>=.5))
    tn=w@((1-y)*(p<.5))
    f1=2*tp/(len(y)+tp-tn)
    bins=np.eye(10)[np.minimum((p*10).astype(int),9)]
    ece=np.abs(w@((p-y)[:,None]*bins)).sum(1)/len(y)
    return np.stack((auc,ap,w@(p-y)**2/len(y),w@np.logaddexp(0,(1-2*y)*z)/len(y),ece,tp/y.sum(),tn/(1-y).sum(),f1))

def run():
    summary=pd.concat([pd.read_csv(out/f'backbone_{k}.csv',index_col=0) for k in ['oct_only','multimodal']]+[pd.read_csv(out/f,index_col=0) for f in ['additional_mil.csv','distillation.csv']])
    summary=summary[~summary.index.duplicated()]
    labels=['auc','ap','brier','nll','ece','sensitivity','specificity','f1','worst_auc']
    rows=[]
    for name,row in summary.iterrows():
        sep='_all_' if '_all_' in name else '_oct_'
        tag,m=name.split(sep,1)
        scores=read(tag+sep[:-1],m)[0].astype(float)
        data=[]
        for c in b.centers:
            idx=b.groups==c
            y=b.y[idx].astype(float)
            w=counts(y)
            data.append(np.mean([draw(y,v[idx],w) for v in scores],0))
        mean=np.mean(data,0)
        worst=np.min(np.asarray(data)[:,0],0)
        for k,v in zip(labels,[*mean,worst]):
            lo,hi=np.quantile(v,[.025,.975])
            if k=='auc':np.testing.assert_allclose([lo,hi],[row.auc_low,row.auc_high],atol=1e-9)
            rows.append(dict(method=name,metric=k,estimate=row[k],low=lo,high=hi))
    pd.DataFrame(rows).to_csv(out/'metric_intervals.csv',index=False)
if __name__=='__main__':run()
