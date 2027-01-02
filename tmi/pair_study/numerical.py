"""Solver audit only, with source matrices from the three all-source Exact heads."""
import math
import os
import numpy as np
import pandas as pd
import torch as t
from .model import Paired, loglift
from .train import seeds, name
from .report import write, OLD


def monte_carlo(mat, order):
    k=mat.size(-1)
    energies=mat[...,t.arange(k,device=mat.device),order].sum(-1)
    return mat.diagonal(dim1=-2,dim2=-1).mean(-1)-(energies.logsumexp(-1)-math.log(len(order)))/k


def evaluate(m, fn):
    a=m.detach().requires_grad_()
    val=fn(a)
    grad=t.autograd.grad(val.sum(),a)[0]
    assert grad.isfinite().all() and val.isfinite().all()
    return val.detach().double(),grad.detach().double()


def main():
    os.umask(0o077)
    t.set_num_threads(1)
    rows=[]
    raw=np.load("private/projectedA.npy",mmap_mode="r")
    with np.load(OLD/"source_norm.npz") as normal:
        mu=t.tensor(normal["mu"],device="cuda")
        sd=t.tensor(normal["sd"],device="cuda").clamp_min(1e-5)
    for seed in seeds:
        net=Paired("Exact").cuda().eval()
        net.load_state_dict(t.load(name("common","all","external",seed,"Exact").with_suffix(".pt"),
                                   map_location="cpu",weights_only=True))
        rng=np.random.default_rng(99921+seed)
        totals={}
        for i in range(0,len(raw),32):
            with t.no_grad():
                x=t.tensor(raw[i:i+32],device="cuda",dtype=t.float32)
                h=net.proj(((x-mu)/sd).clamp(-6,6)).flatten(1,2)
                m=net.matrix(h,None,(10,)*12,None,"Exact")
                assert m.abs().max()<=4.00001
            idx=t.as_tensor(rng.random((1024,12)).argsort(1),device="cuda")
            ref,g=evaluate(m.double(),loglift)
            gap=ref[:,1]-ref[:,0]
            for tag,s in (("DP",0),("Rows",0),("MC32",32),("MC256",256),("MC1024",1024)):
                if s:
                    fn=lambda a:monte_carlo(a,idx[:s])
                elif tag=="DP":
                    fn=loglift
                else:
                    fn=lambda a:loglift(a,rows=True)
                v,grad=evaluate(m,fn)
                e=v[:,1]-v[:,0]-gap
                if tag=="DP":
                    assert e.abs().max()<2e-5 and (grad-g).abs().max()<1e-5
                totals.setdefault(tag,[]).append([len(m),(ref-v).abs().sum().item()/2,
                                                e.abs().sum().item(),e.square().sum().item(),
                                                (grad-g).square().sum().item(),g.square().sum().item(),
                                                (grad-g).abs().max().item(),e.abs().max().item()])
        for tag,values in totals.items():
            a=np.asarray(values)
            n,ll,mae,sse,gs,gt=a[:,:6].sum(0)
            assert n==984
            rows.append(dict(seed=seed,method=tag,n=int(n),lift_mae=ll/n,delta_mae=mae/n,
                             delta_rmse=np.sqrt(sse/n),relative_grad_norm=np.sqrt(gs/gt),
                             max_grad_error=a[:,6].max(),max_delta_error=a[:,7].max()))
    df=pd.DataFrame(rows)
    write(df,"solver")
    print(df.groupby("method").mean().to_string())


if __name__=="__main__":
    main()
