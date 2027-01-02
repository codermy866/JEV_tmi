"""Supplementary fixed-score analysis. No hospital-specific refitting."""
from itertools import permutations
import numpy as np
import pandas as pd
import torch as t
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from .report import external, write, sample, seeds, manifest
from .transfer import decompose
from .model import loglift


def check():
    t.manual_seed(157)
    for k in range(1,8):
        a=t.rand(5,2,k,k,dtype=t.double)*8-4
        val=decompose(a)
        p=t.tensor(list(permutations(range(k))))
        diag=a[:,:,t.arange(k),p].mean(-1)
        mean=(diag[:,1]-diag[:,0]).mean(-1)
        t.testing.assert_close(val["specific"],diag[:,1,0]-diag[:,0,0]-mean)
        t.testing.assert_close(val["perm_sd"],(diag[:,1]-diag[:,0]).std(-1,unbiased=False))
        shuf=a[:,:,:,p[-1]]
        diff=lambda m:loglift(m)[:,1]-loglift(m)[:,0]
        t.testing.assert_close(diff(a)-val["specific"],diff(shuf)-decompose(shuf)["specific"])
    print("Permutation means, SDs and invariance verified against enumeration.")


def run():
    check()
    data=external("Exact")
    # Descriptive estimate of the observed correspondence term relative
    # to the uniform one-to-one permutation null, conditional on each patient.
    rows=manifest()
    y0=np.array([int(i["y"]) for i in rows])
    groups=np.array([i["center"] for i in rows])
    full=data["z"]+data["off"]+data["delta"]
    mean=full-data["specific"]
    off=full-data["delta"]
    assert np.allclose(data["specific"][:,data["sites"]==1],0)
    vals={"all":full,"off":off,"perm_mean":mean,"specific_only":off+data["specific"],
          "rows_same_weights":off+data["row_score"]}
    records=[]
    ci=[]
    changes={}
    for j,c in enumerate(sorted(set(groups))):
        mask=groups==c
        y=y0[mask]
        w=sample(y,j)
        cmp=np.logaddexp(0,full[:,mask]*(1-2*y))
        for spec,f in vals.items():
            z=f[:,mask]
            a=np.logaddexp(0,z*(1-2*y))
            dif=w@(a-cmp).mean(0)/len(y)
            changes.setdefault(spec,[]).append(dif)
            for i,s in enumerate(seeds):
                records.append(dict(center=c,seed=s,method=spec,auc=roc_auc_score(y,z[i]),
                                    nll=a[i].mean(),nll_diff=(a[i]-cmp[i]).mean(),
                                    nll_neg=a[i,y==0].mean(),nll_pos=a[i,y==1].mean(),
                                    mean_deviation=np.abs(expit(z[i])-expit(full[i,mask])).mean()))
        def rec(name,d):
            delta=d[:,mask]
            for i,s in enumerate(seeds):
                ci.append(dict(center=c,seed=s,metric=name,value=delta[i].mean(),sd=delta[i].std(),
                               mean_abs=np.abs(delta[i]).mean(),pos=delta[i,y==1].mean(),
                               neg=delta[i,y==0].mean(),auc=roc_auc_score(y,delta[i])))
        for k in ("delta","specific","perm_sd"):
            rec(k,data[k])
        rec("pair_independent",data["delta"]-data["specific"])
        rec("row_minus_exact",data["row_score"]-data["delta"])
    top=[]
    for c in sorted(set(groups)):
        m=(groups==c)&(data["sites"]>=2)
        for i,s in enumerate(seeds):
            top.append(dict(center=c,seed=s,n=m.sum(),chance=(1/data["sites"][m]).mean(),
                            matching0=data["top0"][i,m].mean(),matching1=data["top1"][i,m].mean()))
    table=pd.DataFrame(records)
    summary=table.groupby("method").mean(numeric_only=True).drop(columns="seed")
    for method,v in changes.items():
        d=np.mean(v,0)
        np.testing.assert_allclose(d[0],summary.loc[method,"nll_diff"],atol=1e-8)
        summary.loc[method,"low"],summary.loc[method,"high"]=np.quantile(d[1:],[.025,.975])
    write(summary.reset_index(),"permutation_mean")
    write(table,"permutation_detail")
    write(pd.DataFrame(top),"retrieval")
    write(pd.DataFrame(ci),"components")
    print(summary.round(6))


if __name__=="__main__":
    run()
