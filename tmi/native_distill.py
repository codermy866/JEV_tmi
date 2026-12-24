"""Budget-matched adaptation, never reported as the original WSI training recipe."""
import time
import torch as t,numpy as np
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import native_mil as runner
from native_mil import b,s
from native_stats import read,evaluate,paired,out
import pandas as pd
class Distill(nn.Module):
    def __init__(self,d,m):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(5120,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.25))
        self.att=nn.Sequential(nn.Linear(256,64),nn.Tanh(),nn.Linear(64,2))
        self.val=nn.Linear(256,2)
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(256,64),nn.GELU(),nn.Linear(64,2)) for _ in range(2)])
    def forward(self,x,y,offset,g,teacher=None):
        x=x.flatten(1,2)
        h=self.proj(x[...,:5120])
        a=self.att(h)
        loss=0.
        if self.epoch<10 and self.training:
            mask=(a>0).float()+a.sigmoid()-a.sigmoid().detach()
            loss=(mask.mean()-.4).square()
        else:
            logits=t.stack([v(x[...,5120:]) for v in self.experts])
            mask=(logits.mean(0)>0).float()
            if self.training:
                prob=logits.sigmoid()
                hard=(logits>0).float()+prob-prob.detach()
                target=(a.detach()>0).float()
                rate=(1-(1-hard).prod(-1)).mean((1,2))
                target_rate=target.amax(-1).mean()
                loss=(rate-target_rate).square().mean()
                if t.rand((),generator=g,device=x.device)<.4:
                    loss=loss+(logits-a.detach()).abs().mean()
                else:loss=loss+(hard-target).abs().mean()
        weights=a.softmax(1)*mask
        score=(weights*self.val(h)).sum(1)/weights.sum(1).clamp_min(1e-6)
        return offset+score[:,1]-score[:,0],loss

def make():
    d=Path('private/thumbs')
    d.mkdir(exist_ok=True)
    for i in range(984):
        f=d/f'{i}.npy'
        if not f.exists():
            rgb=np.load(b.OLD.parent/'pixels'/f'{i}.npz')['x']
            x=rgb.reshape(120,16,14,16,14,3).mean((2,4,5),dtype=np.float32)/255-.5
            np.save(d/'tmp.npy',x.reshape(12,10,256))
            (d/'tmp.npy').replace(f)
        if i%100==0:print(i,flush=True)
    np.save('private/thumbs.npy',np.stack([np.load(d/f'{i}.npy') for i in range(984)]))
def run():
    runner.MIL=Distill
    pix=t.tensor(np.load('private/thumbs.npy'),device='cuda')
    for c in b.centers:
        tr,te,x,_,offset,*_=b.split(b.loadX(),c,'outer')
        x=t.cat([x,pix],-1)
        for mode in ['oct','all']:
            for seed in s.SEEDS:runner.fit(x,tr,te,offset if mode=='all' else t.zeros_like(offset),c,seed,'AHDMIL_adapted','jev_'+mode)
        del x,offset,_
    z={};r=[];pairs=[]
    for mode in ['oct','all']:
        k='jev_'+mode
        for m in ['exact','AHDMIL_adapted']:
            z[k+'_'+m],v=read(k,m)
            r.append(v)
        pairs.append((k+'_exact',k+'_AHDMIL_adapted'))
    c,h,d=evaluate(z)
    h.to_csv(out/'distillation.csv')
    c.to_csv(out/'distillation_centers.csv',index=False)
    paired(pairs,h,d).to_csv(out/'distillation_pairs.csv',index=False)
    pd.DataFrame(r).to_csv(out/'distillation_compute.csv',index=False)
if __name__=='__main__':
    if not Path('private/thumbs.npy').exists():make()
    run()
