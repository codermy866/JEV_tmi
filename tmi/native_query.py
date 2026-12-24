"""Source-only controls; same budget, frozen native decoder, no held patient."""
from native_expand import split
from native_screen import features,validate,InterventionJEV,p,y
from pathlib import Path
import numpy as np,torch as t,pandas as pd
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
class Resampler(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.mode=m
        d=5120
        if m=='V06':self.q=nn.Parameter(t.zeros(49,d))
        elif m=='concat':
            self.a=nn.Linear(10*d,2,bias=False)
            self.b=nn.Linear(2,d,bias=False)
            nn.init.zeros_(self.b.weight)
        else:
            self.w=nn.Linear(d,1,bias=False)
            nn.init.zeros_(self.w.weight)
            self.a=nn.Linear(d,8,bias=False)
            self.b=nn.Linear(8,d,bias=False)
            nn.init.zeros_(self.b.weight)
    def forward(self,x):
        mu=x.mean(1)
        if self.mode=='V06':
            a=(x*self.q).sum(-1,keepdim=True)/(x.size(-1)**.5)
            return mu+((a.softmax(1)-.1)*x).sum(1)
        if self.mode=='concat':
            return mu+self.b(self.a(x.transpose(1,2).flatten(2)))
        u=mu+((self.w(x).softmax(1)-.1)*x).sum(1)
        return u+self.b(F.gelu(self.a(u)))
def run():
    net=InterventionJEV(p)
    src=[c for c in split if c!='wuhan']
    tr=np.concatenate([split[c][0] for c in src])
    va=np.concatenate([split[c][1] for c in src])
    labels=np.array([y(i) for i in va]).reshape(4,8)
    records=[]
    for name in ['mean','V06','matched_MLP','concat']:
        t.manual_seed(17)
        model=None
        if name!='mean':
            model=Resampler(name).cuda()
            opt=t.optim.AdamW(model.parameters(),lr=.00012,weight_decay=.02)
            for i in tr:
                a,c=features(i)
                z=model(a.float())
                assert t.equal(z.bfloat16(),a.float().mean(1).bfloat16())
                z.backward(t.load(f'private/confirm/g{i}.pt',map_location='cuda',weights_only=True)/len(tr))
            assert t.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)>0
            opt.step()
        scores=validate(net,model,va).reshape(4,8)
        for c,q,l in zip(src,scores,labels):
            records.append(dict(source=c,method=name,params=sum(p.numel() for p in model.parameters()) if model else 0,auc=roc_auc_score(l,q),nll=np.logaddexp(0,(1-2*l)*q).mean()))
        print(name,flush=True)
    pd.DataFrame(records).to_csv('results/native/source_query_controls.csv',index=False)
if __name__=='__main__':run()
