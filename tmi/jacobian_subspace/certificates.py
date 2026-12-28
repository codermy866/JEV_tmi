"""Stable false negatives under each family of admissible masks."""
from .subspace import D, b, load
import numpy as np
import pandas as pd

def maxima(a):
    # Positive denominator: the sign is that of sum_i w_i (v_i+offset).
    site = a.sum(-1)
    full = site.sum(1)
    block = np.lib.stride_tricks.sliding_window_view(a, 5, axis=-1).sum(-1)
    return dict(full=full, site=full-site.min(1),
                random=np.sort(a,axis=-1)[:,:,5:].sum((1,2)),
                window=block.max(2).sum(1),
                gap=(site-block.min(2)).sum(1),
                shift=np.maximum(a[:,:,::2].sum(2),a[:,:,1::2].sum(2)).sum(1))

def run():
    df=pd.read_csv(D/'sampling.csv')
    for (tag,m,s),sub in df.groupby(['tag','m','s']):
        w,v,o=load(m,s,tag)
        a=w*(v+o[:,None,None])
        upper=maxima(a)
        eps=1e-12*(1+np.abs(a).sum((1,2)))
        for i,r in sub.iterrows():
            pos=(b.groups==r.c)&(b.y==1)
            df.loc[i,'stableFN']=((upper['full']<0)&(upper[r.kind]<-eps))[pos].mean()
    assert (df.stableFN<=df.persistent_FN+1e-12).all()
    keys=['tag','m','s','c']
    ref=df.query("kind=='random'").merge(pd.read_csv(D/'detail.csv'),on=keys,validate='1:1')
    np.testing.assert_allclose(ref.stableFN_x,ref.stableFN_y)
    df.to_csv(D/'sampling.csv',index=False)
    df.groupby(['tag','m','kind']).mean(numeric_only=True).drop(columns='s').to_csv(D/'Table3.csv')
    print(df.query("tag=='projectedA' and m=='R4'").groupby('kind')[['persistent_FN','stableFN']].mean())
if __name__=='__main__':
    run()
