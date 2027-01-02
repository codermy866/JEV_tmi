"""Validate fold coverage, patient isolation, model outputs and the public tables."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .train import name, jobs, b, seeds, ROOT, D, P, BUDGETS
from .model import ARMS, REPLAYS
from .report import write, MAIN, MECH, METHODS


def verify(taskgroup="all", partial=False):
    records=[]
    seen=set()
    times={}
    for kind,c,h in jobs():
        if taskgroup!="all" and kind!=taskgroup:
            continue
        tr=np.flatnonzero((b.groups!=c)&(b.groups!=h))
        te=np.flatnonzero((b.groups==c)|(b.groups==h))
        assert not np.intersect1d(tr,te).size and len(tr)+len(te)==984
        ref=None
        for s in seeds:
            for m in ARMS:
                path=name(kind,c,h,s,m)
                if partial and not path.exists():
                    continue
                with np.load(path) as a:
                    assert a["sig"].item() not in seen
                    seen.add(a["sig"].item())
                    np.testing.assert_array_equal(a["ids"],te)
                    assert not np.intersect1d(a["ids"],tr).size
                    param=int(a["params"])
                    assert param==1328258 + (0 if m=="FullVar" else 257*64)
                    log=a["log"]
                    batches=(len(tr)+63)//64
                    assert log.shape==(20*batches,5) and np.isfinite(log).all()
                    assert log[:,-1].min()>0 and log[:,0].min()>=0
                    if h=="external":
                        assert not len(te) and path.with_suffix(".pt").is_file()
                    else:
                        assert len(te)>0
                        for k in ["z","delta","off","f"]:
                            assert a[k].shape==(len(te),) and np.isfinite(a[k]).all()
                        if ref is None:
                            ref=a["off"]
                        np.testing.assert_allclose(a["off"],ref,atol=2e-6)
                        ll=a["l"]
                        assert ll.shape==(len(te),2) and np.isfinite(ll).all()
                        np.testing.assert_allclose(a["off"]+a["z"]+a["delta"],a["f"],atol=1e-6)
                        if m not in ("Diag","Plain"):
                            np.testing.assert_allclose(ll[:,1]-ll[:,0],a["delta"],atol=1e-6)
                        if m=="Plain":
                            np.testing.assert_allclose(ll[:,0],a["delta"],atol=1e-6)
                        if h=="outer":
                            for k in list(BUDGETS)+(list(REPLAYS) if m=="Exact" else []):
                                assert a[k].shape==(len(te),) and np.isfinite(a[k]).all()
                            if m=="Exact":
                                np.testing.assert_allclose(a["Off"],a["z"])
                    start=float(a["start"])
                    records.append(dict(protocol=kind,held1=c,held2=h,method=m,seed=s,
                                        patients_train=len(tr),patients_evaluated=len(te),
                                        parameters=param,epochs=20,steps=len(log),
                                        gpu=int(a["gpu"]),seconds=float(a["elapsed"]),
                                        eval_or_save_seconds=float(a["infer_s"]),peak_MiB=float(a["peak"]),
                                        grad_peak=float(log[:,4].max()),bce_1=log[:batches,0].mean(),
                                        bce_20=log[-batches:,0].mean(),fullvar_20=log[-batches:,1].mean(),
                                        auxiliary_20=log[-batches:,2].mean(),
                                        delta_rms_20=np.sqrt(log[-batches:,3].mean())))
                    times[len(records)-1]=start
    df=pd.DataFrame(records)
    assert not df.duplicated(["protocol","held1","held2","method","seed"]).any()
    print("validated",len(df),"unique fits; per card",df.groupby("gpu").size().to_dict(),flush=True)
    if partial:
        return
    assert len(df)=={"common":384,"internal":360,"all":744}[taskgroup]
    if taskgroup=="all":
        assert len(list(ROOT.glob('*.npz')))==744 and len(list(ROOT.glob('*.pt')))==24
        assert set(df.gpu)=={0,1} and set(df.seed)==set(seeds)
        df["start_s"]=[v-min(times.values()) for v in times.values()]
        write(df,"fits")
        g=df.groupby(["method","protocol"])
        write(g.agg(fits=("seed","size"),parameters=("parameters","first"),
                    mean_s=("seconds","mean"),max_MiB=("peak_MiB","max"),
                    peak_grad=("grad_peak","max"),first_bce=("bce_1","mean"),
                    final_bce=("bce_20","mean"),final_aux=("auxiliary_20","mean")).reset_index(),"compute")
        timeline=[]
        for card,grp in df.groupby("gpu"):
            for minute in range(int((df.start_s+df.seconds).max()//60)+1):
                a=minute*60
                dur=(np.minimum(grp.start_s+grp.seconds,a+60)-np.maximum(grp.start_s,a)).clip(lower=0)
                timeline.append(dict(gpu=card,minute=minute,started=int(grp.start_s.between(a,a+60,inclusive="left").sum()),
                                     active_process_seconds=dur.sum(),peak_worker_MiB=grp.peak_MiB[dur>0].max() if (dur>0).any() else 0))
        write(pd.DataFrame(timeline),"gpu_timeline")


def csv(k):
    df=pd.read_csv(D/(k+".csv"))
    assert len(df) and not df.isna().any().any() and np.isfinite(df.select_dtypes("number")).all().all()
    return df


def gates():
    decisions=[]
    for kind in ["common","internal","external"]:
        ext=kind=="external"
        summary=csv(kind+"_summary").set_index("method")
        detail=csv(kind+"_detail")
        cen=csv(kind+"_centers").set_index(["method","center"])
        pairs=csv(kind+"_paired").set_index(["ref","metric"])
        thr=csv(kind+"_thresholds")
        assert set(summary.index)==set(METHODS)
        assert len(detail)==len(thr)==len(METHODS)*3*(3 if ext else 5)
        if ext:
            assert thr.groupby(["method","seed"]).cut.nunique().max()==1
        assert not detail.duplicated(["method","center","seed"]).any()
        assert cen.loc["clinical","n"].sum()==(972 if ext else 984)
        for k in ["auc","nll","nll_neg","nll_pos","brier","ap","ece","se","sp"]:
            np.testing.assert_allclose(detail.groupby("method")[k].mean(),summary[k].sort_index(),atol=1e-9)
            if k in ("ap","ece"):
                continue
            for m in METHODS:
                if m!="Exact":
                    np.testing.assert_allclose(summary.loc["Exact",k]-summary.loc[m,k],
                                               pairs.loc[(m,k),"diff"],atol=1e-9)
        def add(gate,v,limit,higher=True,strict=True):
            signed=(v-limit)*(1 if higher else -1)
            decisions.append(dict(protocol=kind,gate=gate,value=v,limit=limit,
                                  higher=higher,strict=strict,passed=(signed>0 if strict else signed>=0)))
        fam=pairs[pairs.family!="descriptive"]
        assert len(fam)==(4 if ext else 10)
        for (ref,metric),r in fam.iterrows():
            hi=metric=="auc"
            add(metric+"_ci_"+ref,r.low if hi else r.high,0,hi)
            add(metric+"_holm_"+ref,r.holm,.05,False)
        if not ext:
            add("nll_upper_FullVar",pairs.loc[("FullVar","nll"),"high"],.005,False,False)
        for ref in (("FullVar","clinical") if ext else ("FullVar",)):
            for k in ["se","sp"]:
                delta=cen.loc["Exact",k]-cen.loc[ref,k]
                add("worst_delta_"+k+"_"+ref,delta.min(),-.02,True,False)
        print(kind,summary.loc[["clinical","FullVar","Exact"],["auc","nll","se","sp"]].round(4))
    write(pd.DataFrame(decisions),"gates")
    for path in D.glob("*.csv"):
        csv(path.stem)
    print("Public numeric tables verified.")


if __name__=="__main__":
    if sys.argv[1]=="partial":
        verify(partial=True)
    elif sys.argv[1]=="all":
        verify()
        gates()
    else:
        verify(sys.argv[1])
