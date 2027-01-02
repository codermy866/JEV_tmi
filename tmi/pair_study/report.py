"""One patient per test fold. All comparisons reuse the same stratified patient draws."""
from functools import lru_cache
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from .train import name, b, seeds, BUDGETS, P, D
from .model import ARMS, REPLAYS
from transport.pages import P as OLD, manifest
from transport.report import sample, scalar, bootstrap, adjust, interval, W, threshold

METHODS = ("clinical",) + ARMS + REPLAYS
MAIN = ("FullVar", "Shuffle", "Marginal", "Plain")
MECH = ("Rows", "Diag", "Blocks") + REPLAYS


def write(df, filename):
    assert len(df) and not df.isna().any().any(), filename
    assert np.isfinite(df.select_dtypes(include="number")).all().all(), filename
    assert not set(df.columns) & {"id","ids","patient","patient_key","case_id","age","prediction",
                                   "hpv","tct","probability","path","filename","label","features"}
    for k, series in df.select_dtypes(include="object").items():
        assert k in {"protocol","center","method","metric","family","ref","mask","held1","held2",
                     "subset","gate","kind","phase","unit","state","test","arm"}
        assert series.str.fullmatch("[a-zA-Z0-9_]+").all(), k
    D.mkdir(exist_ok=True, parents=True)
    dst = D/(filename+".csv")
    if dst.exists():
        pd.testing.assert_frame_equal(pd.read_csv(dst),df.reset_index(drop=True),check_dtype=False,
                                      rtol=1e-7,atol=1e-9)
    else:
        df.to_csv(dst, index=False, mode="x")


@lru_cache(None)
def source(kind, c, h, s, m):
    a = "Exact" if m in REPLAYS or m=="clinical" else m
    with np.load(name(kind,c,h,s,a)) as d:
        select = b.groups[d['ids']] == (c if h=="outer" else h)
        ids = d['ids'][select]
        expected = np.flatnonzero(b.groups==(c if h=="outer" else h))
        np.testing.assert_array_equal(ids, expected)
        return {k:d[k][select].astype(float) for k in d.files
                if k in ("z","off","f","l","delta",*REPLAYS,*BUDGETS)}


@lru_cache(None)
def external(m):
    arm = "Exact" if m in REPLAYS or m=="clinical" else m
    with np.load(P/f"transfer_{arm}.npz") as d:
        return {k:d[k].astype(float) for k in d.files}


def predictions(data, m):
    if m=="clinical":
        return data["off"]
    if m in REPLAYS:
        return data["off"]+data[m]
    return data["off"]+data["z"]+data["delta"]


def extract(kind, c, sel, m):
    if kind=="external":
        data = external(m)
        vals = {k: v[:,sel] for k,v in data.items() if v.ndim == 2}
        vals["off"] = np.broadcast_to(data["off"][sel], (3,sel.sum()))
        vals["l"] = np.stack([vals["l0"],vals["l1"]],axis=-1)
    else:
        a = [source(kind,c,"outer",s,m) for s in seeds]
        vals = {k:np.stack([i[k] for i in a]) for k in a[0]}
    return vals, predictions(vals,m)


def cut_data(kind,c):
    idx = np.concatenate([np.flatnonzero(b.groups==h) for h in b.centers if h!=c])
    wt = np.column_stack([W[h] for h in b.centers if h!=c]).astype(np.int16)
    assert len(idx)==wt.shape[1] and (b.groups[idx]!=c).all()
    return b.y[idx], np.vstack([np.ones((1,len(idx)),dtype=np.int16),wt])


def calibration(y,f):
    # Descriptive calibration on evaluation predictions only. No change to predictions.
    def fn(w):
        z = w[0]+w[1]*f
        diff = expit(z)-y
        return np.logaddexp(0,(1-2*y)*z).mean(), np.array([diff.mean(),diff@f/len(y)])
    out = minimize(fn, [0.,1.], jac=True, method="BFGS", tol=1e-9)
    assert np.linalg.norm(out.jac)<1e-6
    return dict(cal_intercept=out.x[0], cal_slope=out.x[1])


def cuts(kind,c,m,src_y,wt):
    ext = kind=="external"
    # Counterfactual inference keeps the candidate's original threshold fixed.
    a = "Exact" if m in REPLAYS else m
    result=[]
    for s in seeds:
        v = []
        for h in b.centers:
            if h==c:
                continue
            d = source("common",h,"outer",s,a) if ext else source(kind,c,h,s,a)
            v.append(predictions(d,a))
        f = np.concatenate(v)
        t = threshold(f,src_y,wt)
        assert (f[src_y==1]>=t[0]).mean()>=.9
        result.append(t)
    return result


def metrics(y, f, th):
    q=scalar(y,f,th)
    loss=np.logaddexp(0,(1-2*y)*f)
    return dict(**q, nll_neg=loss[y==0].mean(), nll_pos=loss[y==1].mean())


def family(kind,ref,metric):
    if kind=="external":
        return "transfer" if ref in ("clinical","FullVar") and metric in ("auc","nll") else "descriptive"
    if metric=="auc":
        if ref in MAIN:
            return "efficacy"
        if ref in MECH:
            return "mechanism"
    return "descriptive"


def calc(kind):
    ext = kind=="external"
    assert kind in ("common","internal","external")
    if ext:
        rec=manifest()
        g=np.array([r["center"] for r in rec])
        Y=np.array([int(r["y"]) for r in rec])
        masks=dict(np.load(OLD/"subsets.npz"))
        assert len(Y)==972 and Y.sum()==235
    else:
        g,Y=b.groups,b.y
    detail,thr,mech,budget,subsets,old,ci,paired=[],[],[],[],[],[],[],[]
    records={m:[] for m in METHODS}
    cache={}
    for j,c in enumerate(sorted(set(g))):
        sel=g==c
        y=Y[sel]
        w = sample(y,j) if ext else np.vstack([np.ones(sel.sum()),W[c]]).astype(np.int16)
        assert w.shape==(10001,len(y)) and (w[:,y==1].sum(1)==y.sum()).all()
        src_y,wt=cut_data(kind, None if ext else c)
        base=extract(kind,c,sel,"clinical")[1]
        for m in METHODS:
            data,f=extract(kind,c,sel,m)
            np.testing.assert_allclose(data["off"],base,atol=2e-6)
            assert f.shape==(3,sel.sum()) and np.isfinite(f).all()
            if ext and m in cache:
                ts=cache[m]
            else:
                ts=cuts(kind, None if ext else c, m, src_y,wt)
                if ext:
                    cache[m]=ts
            for i,s in enumerate(seeds):
                a=f[i]
                t=ts[i][0]
                meta=dict(center=c,method=m,seed=s)
                lo,hi=np.quantile(ts[i][1:],[.025,.975])
                thr.append(dict(**meta,cut=t,low=lo,high=hi,source_n=len(src_y)))
                q=metrics(y,a,t)
                detail.append(dict(**meta,n=len(y),positives=y.sum(),**q,**calibration(y,a),
                                   oct_sd=(a-base[i]).std(),oct_mean=(a-base[i]).mean()))
                if ext and m not in REPLAYS:
                    for k in ("full120","full60","complete12"):
                        mask=masks[k][sel]
                        if len(np.unique(y[mask]))==2:
                            subsets.append(dict(**meta,subset=k,n=mask.sum(),**metrics(y[mask],a[mask],t)))
                if m not in ARMS:
                    continue
                l=data["l"][i]
                d=data["delta"][i]
                z=data["z"][i]
                only=z+base[i]
                mech.append(dict(**meta,delta_mean=d.mean(),delta_sd=d.std(),
                                 delta_pos=d[y==1].mean(),delta_neg=d[y==0].mean(),
                                 delta_auc=roc_auc_score(y,d),z_sd=z.std(),
                                 own_lift=l[np.arange(len(y)),y].mean(),
                                 other_lift=l[np.arange(len(y)),1-y].mean(),
                                 aug_loss=(np.logaddexp(0,(1-2*y)*a)-np.logaddexp(0,(1-2*y)*only)).mean(),
                                 augment_flip=((a>=t)!=(only>=t)).mean()))
                if not ext:
                    for key in BUDGETS:
                        v=data[key][i]+base[i]
                        result=metrics(y,v,t)
                        budget.append(dict(**meta,mask=key,**result,extra_loss=result["nll"]-q["nll"],
                                           delta_auc=result["auc"]-q["auc"],
                                           abs_logit=np.abs(v-a).mean(),mae=np.abs(expit(a)-expit(v)).mean(),
                                           flip=((a>=t)!=(v>=t)).mean()))
            bs=bootstrap(w,y,f,ts)
            for label,key in ((0,"nll_neg"),(1,"nll_pos")):
                idx=y==label
                zloss=np.logaddexp(0,(1-2*label)*f[:,idx]).mean(0)
                bs[key]=w[:,idx]@zloss/idx.sum()
            records[m].append(bs)
        for m in ("R4","Total","Bound"):
            f=np.load(OLD/f"{kind}_{m}.npy")[:,sel].astype(float)
            for i,s in enumerate(seeds):
                loss=np.logaddexp(0,(1-2*y)*f[i])
                old.append(dict(method=m,center=c,seed=s,auc=roc_auc_score(y,f[i]),nll=loss.mean()))
        print(time.strftime("%T"),kind,c,"computed",flush=True)
    df=pd.DataFrame(detail)
    assert not df.duplicated(["method","center","seed"]).any()
    centers=df.drop(columns="seed").groupby(["method","center"]).mean()
    means=centers.drop(columns=["n","positives"]).groupby(level=0).mean()
    for k in ("auc","se","sp"):
        means["worst_"+k]=centers.groupby(level=0)[k].min()
    means["worst_nll"]=centers.groupby(level=0).nll.max()
    means["worst_excess_nll"]=(centers.nll.unstack()-centers.nll.loc["clinical"]).max(axis=1)
    scores={}
    for m,draws in records.items():
        scores[m]={}
        for k in draws[0]:
            v=np.mean([r[k] for r in draws],axis=0)
            assert np.isclose(v[0],means.loc[m,k],atol=1e-8,rtol=0),(m,k,v[0],means.loc[m,k])
            scores[m][k]=v
            lo,hi=np.quantile(v[1:],[.025,.975])
            ci.append(dict(method=m,metric=k,value=v[0],low=lo,high=hi))
    for ref in METHODS:
        if ref=="Exact":
            continue
        for k,z in scores[ref].items():
            x=scores["Exact"][k]-z
            paired.append(dict(family=family(kind,ref,k),method="Exact",ref=ref,metric=k,
                               diff=x[0],**interval(x[1:])))
    paired=pd.concat([adjust(a) for _,a in pd.DataFrame(paired).groupby("family")])
    extras=[("budget",budget)] if not ext else [("subsets",subsets)]
    for name,table in [("summary",means.reset_index()),("centers",centers.reset_index()),
                       ("detail",df),("ci",ci),("paired",paired),("thresholds",thr),("mechanism",mech),
                       ("history",old)]+extras:
        write(pd.DataFrame(table),kind+"_"+name)
    print(means[["auc","ap","nll","se","sp"]].round(5),flush=True)
    print(paired.query("family!='descriptive'").round(6),flush=True)


if __name__=="__main__":
    calc(sys.argv[1])
