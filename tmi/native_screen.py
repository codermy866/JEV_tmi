"""Exact first-step gradient reuse with explicit nonlinear validation."""
import os,sys,json,time
from pathlib import Path
import numpy as np,torch as t
from native_replay import rows,p,InterventionJEV,out
from native_train import checkpoint_model,logit,loss_grad
from native_pilot import features
from native_slots import Slot
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
import pandas as pd
d=Path('private/screen')
d.mkdir(exist_ok=True)
centers=sorted(set(v['center'] for v in rows))
r=np.random.default_rng(17)
split={}
for c in centers:
    pool=[r.permutation([i for i,v in enumerate(rows[:560]) if v['center']==c and int(v['y'])==k])[:4] for k in [0,1]]
    assert all(len(v)==4 for v in pool)
    split[c]=[np.concatenate([v[:2] for v in pool]),np.concatenate([v[2:] for v in pool])]
def path(i):return d/f'g{i}.pt'
def y(i):return float(rows[i]['y'])
def calc(net,x,c):
    return logit(net,t.cat([x.to(t.bfloat16),c]))
def gradients(net):
    checkpoint_model(net)
    for tr,va in split.values():
        for i in tr:
            if path(i).exists():continue
            x,c=features(i)
            z=x.float().mean(1).detach().requires_grad_(True)
            score=calc(net,z,c)
            g=t.autograd.grad(F.binary_cross_entropy_with_logits(score,score.new_tensor(y(i))),z)[0]
            assert t.isfinite(g).all() and g.norm()>0
            t.save(g.cpu(),d/'temp.pt')
            (d/'temp.pt').replace(path(i))
            print('gradient',len(list(d.glob('g*.pt'))),flush=True)
    net.model.eval()
def model(name):
    t.manual_seed(17)
    return Slot(rank=8,mode='attention' if name=='V05' else 'moment').cuda()
def update(name,tr,lr):
    m=model(name)
    opt=t.optim.AdamW(m.parameters(),lr=lr,weight_decay=.02)
    for i in tr:
        x,c=features(i)
        v=m(x.float())
        t.testing.assert_close(v,x.float().mean(1),atol=2e-5,rtol=1e-5)
        assert t.equal(v.bfloat16(),x.float().mean(1).bfloat16())
        grad=t.load(path(i),weights_only=True,map_location='cuda')
        v.backward(grad/len(tr))
    if name in ('V08','V09'):
        for i in tr:
            x,_=features(i)
            for site in x.split(1):
                loss=m.penalty(site.float(),chunk=16,kind='mc' if name=='V08' else 'exact')
                (.1*loss/(12*len(tr))).backward()
    norm=t.nn.utils.clip_grad_norm_(m.parameters(),float('inf'),error_if_nonfinite=True)
    opt.step()
    return m,norm.item()
@t.no_grad()
def validate(net,m,va):
    s=[]
    for i in va:
        x,c=features(i)
        z=x.float().mean(1) if m is None else m(x.float())
        s.append(calc(net,z,c).item())
    assert np.isfinite(s).all()
    return np.array(s)
def run():
    net=InterventionJEV(p)
    gradients(net)
    for c in centers:
        va=split[c][1]
        f=d/f'{c}.npy'
        if not f.exists():
            np.save(d/'tmp.npy',validate(net,None,va))
            (d/'tmp.npy').replace(f)
    records=[]
    for outer in centers:
        src=[c for c in centers if c!=outer]
        tr=np.concatenate([split[c][0] for c in src])
        va=np.concatenate([split[c][1] for c in src])
        assert not set(tr)&set(va) and not any(rows[i]['center']==outer for i in [*tr,*va])
        labels=np.array([y(i) for i in va]).reshape(4,4)
        for trial,lr in enumerate([.00012,.00048],1):
            for name in ['V04','V05','V07','V08','V09']:
                f=d/f'{outer}_{trial}_{name}.npz'
                if not f.exists():
                    if name=='V04':scores=np.concatenate([np.load(d/f'{c}.npy') for c in src]);norm=0.
                    else:
                        m,norm=update(name,tr,lr)
                        scores=validate(net,m,va)
                    np.savez(d/'tmp.npz',scores=scores,norm=norm)
                    (d/'tmp.npz').replace(f)
                with np.load(f) as a:
                    scores=a['scores'].reshape(4,4)
                    records.append(dict(outer=outer,trial=trial,method=name,gradient_norm=float(a['norm']),source_auc=np.mean([roc_auc_score(v,q) for v,q in zip(labels,scores)]),source_nll=np.logaddexp(0,(1-2*labels)*scores).mean()))
                print(outer,trial,name,flush=True)
    pd.DataFrame(records).to_csv('results/native/visual_slot_compression.csv',index=False)
if __name__=='__main__':run()
