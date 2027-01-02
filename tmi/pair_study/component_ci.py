"""Paired patient uncertainty for the supplemental frozen score decomposition."""
import numpy as np
import pandas as pd
from .report import external, sample, manifest, write


def run():
    rows=manifest()
    data=external("Exact")
    y=np.asarray([int(r["y"]) for r in rows])
    g=np.asarray([r["center"] for r in rows])
    terms=dict(correspondence=data["specific"], independent=data["delta"]-data["specific"],
               increment=data["delta"],global_oct=data["z"])
    records=[]
    summaries={}
    for j,c in enumerate(sorted(set(g))):
        mask=g==c
        a=y[mask]
        w=sample(a,j)
        for k,d in terms.items():
            z=d[:,mask].mean(0)
            sel=a==1
            pos=w[:,sel]@z[sel]/sel.sum()
            neg=w[:,~sel]@z[~sel]/(~sel).sum()
            for key,r in [("positive",pos),("negative",neg),("gap",pos-neg),("mean",w@z/len(z))]:
                summaries.setdefault((k,key),{})[c]=r
    for (k,key),parts in summaries.items():
        parts["macro"]=np.mean(list(parts.values()),axis=0)
        for c,r in parts.items():
            low,high=np.quantile(r[1:],[.025,.975])
            records.append(dict(metric=k,kind=key,center=c,estimate=r[0],low=low,high=high))
    df=pd.DataFrame(records)
    write(df,"component_ci")
    print(df[df.center=="macro"].round(5).to_string(index=False))


if __name__=="__main__":
    run()
