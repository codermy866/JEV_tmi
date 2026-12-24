"""Source-only technical gate. Never use held labels in training or selection."""
import time,sys,os,json
import torch as t
from torch.nn import functional as F
from native_replay import rows,out,p,InterventionJEV,kw,score
from native_slots import Slot
from pathlib import Path
import numpy as np
import pandas as pd

def features(i):
    a=t.load(f'private/qwen_bf16_224/{i}.pt',map_location='cuda',weights_only=True)['slot'].reshape(12,10,49,5120)
    c=t.load(out/f'{i}.pt',map_location='cuda',weights_only=True)
    return a,c
def loss_grad(net,x,kind):
    total=0.
    for site in x.split(1):
        loss=net.penalty(site.float(),chunk=8,kind=kind)/12
        if loss.requires_grad:(.1*loss).backward()
        total+=loss.detach()
    return total.item()
def gate():
    data=[]
    i=next(i for i,r in enumerate(rows) if r['center']!='wuhan' and (out/f'{i}.npz').exists())
    x,c=features(i)
    for rank in [8,16,32]:
        t.manual_seed(17)
        net=Slot(rank=rank).cuda()
        with t.no_grad():
            z=net(x.float())
            t.testing.assert_close(z,x.float().mean(1),atol=2e-5,rtol=1e-5)
        for kind in ['variance','mc','exact','regroup']:
            t.cuda.reset_peak_memory_stats()
            t.manual_seed(17)
            net.zero_grad(set_to_none=True)
            v=x.flatten(0,1)[t.randperm(120)].view_as(x) if kind=='regroup' else x
            start=time.time()
            reg=loss_grad(net,v,kind)
            grad=t.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True).item()
            if kind=='exact':np.testing.assert_allclose(reg,x.float().var(1,unbiased=False).mean().item()/9,rtol=1e-5)
            data.append(dict(rank=rank,regularizer=kind,loss=reg,grad_norm=grad,seconds=time.time()-start,peak_MiB=t.cuda.max_memory_allocated()/2**20,scope='one_source_initialization'))
            print(data[-1],flush=True)
    pd.DataFrame(data).to_csv('results/native/exact_slot_regularization.csv',index=False)
if __name__=='__main__':gate()
