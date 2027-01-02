"""Combine checked, hospital-weighted tables without re-evaluation or fitting."""
from .verify import csv, D
from .report import write
import pandas as pd
import numpy as np

KINDS=("common","internal","external")


def combined(suffix):
    return pd.concat([csv(kind+'_'+suffix).assign(protocol=kind) for kind in KINDS],
                     ignore_index=True)


def overview():
    s=combined("summary")
    for suffix in ("summary","paired","thresholds","ci","detail","centers","mechanism","history"):
        write(combined(suffix),suffix)
    budget=pd.concat([csv(k+"_budget").assign(protocol=k) for k in KINDS[:2]])
    assert len(budget)==2*8*3*5*3
    group=budget.groupby(["protocol","method","mask"])
    assert group.size().eq(15).all()
    write(group.mean(numeric_only=True).drop(columns="seed").reset_index(),"sampling")
    tab=combined("mechanism")
    write(tab.groupby(["protocol","method"]).mean(numeric_only=True).drop(columns="seed").reset_index(),
          "branch")
    hist=combined("history").groupby(["protocol","method"])[["auc","nll"]].mean().reset_index()
    write(hist,"historical_means")
    data=combined("detail")
    base=data[data.method=="clinical"].set_index(["protocol","center","seed"])
    inc=[]
    for m,part in data.groupby("method"):
        z=part.set_index(["protocol","center","seed"])
        q=z[["nll","auc","nll_neg","nll_pos","brier","se","sp"]]
        diff=(q-base[q.columns]).groupby(level=[0,1]).mean().reset_index().assign(method=m)
        inc.append(diff)
    write(pd.concat(inc,ignore_index=True),"increment_over_clinical")
    ext=csv("external_subsets")
    assert ext.groupby(["method","center","subset"]).size().eq(3).all()
    write(ext.groupby(["method","center","subset"]).mean(numeric_only=True)
          .drop(columns="seed").reset_index(),"subsets")
    ci=combined("ci")
    extra=combined("ap_ece")
    write(extra, "ap_ece")
    ci=pd.concat([ci,extra[extra.kind=="value"].drop(columns="kind")],ignore_index=True)
    for k in ["auc","nll","se","sp","ap","ece"]:
        for col in ["low","high"]:
            t=ci[ci.metric==k][["protocol","method",col]].rename(columns={col:k+"_"+col})
            s=s.merge(t,on=["protocol","method"],validate="one_to_one")
    write(s,"overview")
    checks=[]
    for kind in KINDS:
        r=s[(s.protocol==kind)&(s.method=="FullVar")].iloc[0]
        old=hist[(hist.protocol==kind)&(hist.method=="R4")].iloc[0]
        checks.append(dict(protocol=kind,auc_error=abs(r.auc-old.auc),nll_error=abs(r.nll-old.nll)))
    write(pd.DataFrame(checks),"reference_differences")
    print(pd.DataFrame(checks))
    print("Consolidated tables ready",flush=True)


if __name__=="__main__":
    overview()
