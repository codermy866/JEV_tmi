"""Paired patient intervals for AP and 10-bin calibration error, retaining ties."""
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from .report import b, manifest, METHODS, W, sample, extract, write, scalar


def calc(y, f, w):
    p=expit(f)
    bins=np.minimum((10*p).astype(int),9)
    ece=np.abs(w@((p-y)[:,None]*(bins[:,None]==np.arange(10)))).sum(1)/len(y)
    order=np.argsort(-f)
    # Each positive contributes its weight times the pooled precision of
    # the score threshold at that positive, including all tied scores.
    ends=np.searchsorted(-f[order],-f[y==1],side="right")-1
    count=w[:,order].cumsum(axis=1,dtype=np.int32)[:,ends]
    hits=(w[:,order]*y[order].astype(np.int16)).cumsum(axis=1,dtype=np.int32)[:,ends]
    ap=(w[:,y==1]*hits/np.maximum(1,count)).sum(1)/y.sum()
    q=scalar(y,f,0.)
    np.testing.assert_allclose([ap[0],ece[0]],[q["ap"],q["ece"]],atol=1e-9)
    return np.stack([ap,ece])


def run(kind):
    if kind=="external":
        rows=manifest()
        y=np.asarray([int(r["y"]) for r in rows])
        g=np.asarray([r["center"] for r in rows])
    else:
        y,g=b.y,b.groups
    draws={m:[] for m in METHODS}
    for j,c in enumerate(sorted(set(g))):
        sel=g==c
        a=y[sel]
        w=sample(a,j) if kind=="external" else np.vstack([np.ones(len(a)),W[c]]).astype(np.int16)
        for m in METHODS:
            _,f=extract(kind,c,sel,m)
            draws[m].append(np.mean([calc(a,v,w) for v in f],axis=0))
    scores={m:np.mean(t,axis=0) for m,t in draws.items()}
    records=[]
    for m,r in scores.items():
        for key,tab in [("value",r),("Exact_minus",scores["Exact"]-r)]:
            if key=="Exact_minus" and m=="Exact":
                continue
            for name,v in zip(["ap","ece"],tab):
                low,high=np.quantile(v[1:],[.025,.975])
                records.append(dict(method=m,kind=key,metric=name,value=v[0],low=low,high=high))
    write(pd.DataFrame(records),kind+"_ap_ece")
    print(kind,"AP and ECE intervals verified",flush=True)


if __name__=="__main__":
    run(sys.argv[1])
