"""Select on out-of-hospital source predictions, never on an outer fold."""
from .train import np,b,path,P,D,arms,history,seeds
from .models import main
from native_stats import scalar
import pandas as pd
import hashlib
from functools import lru_cache
methods=history+arms+['QG']
@lru_cache(None)
def load(m,c,h,s):
    idx=np.flatnonzero(b.groups==(c if h=='outer' else h))
    tr=np.flatnonzero((b.groups!=c)&(b.groups!=h))
    with np.load(path(m,c,h,s)) as a:
        assert not np.intersect1d(idx,tr).size and np.array_equal(a['ids'],idx)
        assert h=='outer' or not np.any(b.groups[idx]==c)
        f,o=a['f'].astype(float),a['off'].astype(float)
        assert f.shape==idx.shape and np.isfinite(f).all() and np.isfinite(a['log']).all()
        if m!='QG':
            w=a['w'].astype(float)
            assert (w>0).all() and w.shape==(len(idx),12,10)
            np.testing.assert_allclose((w*a['v']).sum((1,2))+o,f,atol=1e-5)
        record=dict(method=m,outer=c,held=h,seed=s,n=len(idx),seconds=float(a['elapsed']),
                    gpu=int(a['gpu']),peakMB=float(a['peak']),origin='historical' if m in history else 'new')
        if m not in history:record.update(parameters=int(a['parameters']))
    if m!='R4':
        np.testing.assert_allclose(load('R4',c,h,s)[2],o,atol=2e-6)
    return idx,f,o,record
def source(m,c,s):
    ids,fs,os,_=zip(*(load(m,c,h,s) for h in b.centers if h!=c))
    ii=np.concatenate(ids)
    assert np.array_equal(np.sort(ii),np.flatnonzero(b.groups!=c))
    return ii,np.concatenate(fs),np.concatenate(os)
def select():
    tabs=[];locked=[]
    for c in b.centers:
        rows=[]
        for m in methods:
            for s in seeds:
                idx,f,_=source(m,c,s)
                for h in b.centers:
                    if h==c:continue
                    i=b.groups[idx]==h
                    rows.append(dict(outer=c,method=m,seed=s,held=h,**scalar(b.y[idx[i]],f[i])))
        t=pd.DataFrame(rows)
        g=t[t.method.isin(['R4']+main)].groupby('method')[['auc','nll']].mean()
        ok=g[g.auc>=g.loc['R4','auc']-.005]
        best=ok.nll.idxmin()
        if ok.loc['R4','nll']-ok.loc[best,'nll']<.005:best='R4'
        locked.append(dict(outer=c,choice=best,nll=g.loc[best,'nll'],baseline_nll=g.loc['R4','nll'],
                           auc=g.loc[best,'auc'],baseline_auc=g.loc['R4','auc']))
        tabs.append(t)
    frame=pd.DataFrame(locked)
    src=pd.concat(tabs)
    print(frame.to_string(index=False))
    for name,d in [('inner',src),('locked',frame)]:
        file=D/(name+'.csv')
        txt=d.to_csv(index=False)
        if file.exists():assert file.read_text()==txt
        else:file.write_text(txt)
    (P/'lock_digest').write_text(hashlib.sha256((D/'locked.csv').read_bytes()).hexdigest())
if __name__=='__main__':select()
