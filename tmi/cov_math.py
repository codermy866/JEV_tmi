"""Normalized horizontal coverage for full-height windows and separable ratio bounds."""
import itertools,time
from pathlib import Path
import torch as t
import pandas as pd
import numpy as np
OUT=Path('private/results');OUT.mkdir(exist_ok=True,parents=True)
# units of 1/12 frame width, token splits at thirds
WIN=[(0,6),(6,12),(3,9),(1,7),(5,11)]
LAY=[[0,1,j] for j in [2,3,4]]
def mass(windows,cols=3):
 # group identical window IDs (here geometry uniquely identifies the input)
 g=list(dict.fromkeys(windows))
 edges=np.unique([v for a,b in g for v in np.linspace(a,b,cols+1)])
 mid=(edges[1:]+edges[:-1])/2
 count=sum((mid>=a)&(mid<b) for a,b in g)
 unit=np.diff(edges)/np.maximum(count,1)
 out=[]
 for a,b in windows:
  h=np.linspace(a,b,cols+1)
  out.extend([unit[(mid>=l)&(mid<r)].sum()/windows.count((a,b)) for l,r in zip(h,h[1:])])
 return np.array(out)/12
def pool(a,v,m):
 w=(a-a.masked_fill(m<=0,-t.inf).amax(-1,True).nan_to_num(neginf=0)).masked_fill(m<=0,-t.inf).exp()*m
 return (w*v).sum(-1)/w.sum(-1).clamp_min(1e-30)
def solve(n,d,sign,steps=8):
 # B x independent groups x legal options
 with t.no_grad():
  lam=n[:,:,0].sum(1)/d[:,:,0].sum(1)
  for _ in range(steps):
   ix=((n-lam[:,None,None]*d)*sign).argmax(2,True)
   lam=n.gather(2,ix).sum(1).flatten()/d.gather(2,ix).sum(1).flatten()
 return n.gather(2,ix).sum(1).flatten()/d.gather(2,ix).sum(1).flatten()
def check(device):
 t.manual_seed(17)
 base=[WIN[i] for i in LAY[0]]
 a=t.randn(32,9,dtype=t.double);v=t.randn_like(a)
 z=pool(a,v,t.tensor(mass(base)))
 dup=pool(t.cat([a,a[:,:3]],1),t.cat([v,v[:,:3]],1),t.tensor(mass(base+[base[0]])))
 split=pool(a.repeat_interleave(2,1),v.repeat_interleave(2,1),t.tensor(mass(base,6)))
 assert pool(a,v,t.zeros_like(v)).eq(0).all()
 assert np.allclose(mass(WIN[:2]),1/6)
 assert t.allclose(z,dup) and t.allclose(z,split)
 rows=[]
 for ids in LAY:
  m=mass([WIN[i] for i in ids]);assert abs(m.sum()-1)<1e-12
  rows.append(dict(layout=ids[-1],total=m.sum(),minimum=m.min(),maximum=m.max(),copy_error=float((z-dup).abs().max()),split_error=float((z-split).abs().max())))
 pd.DataFrame(rows).to_csv(OUT/'coverage_mass_audit.csv',index=False)
 errors=[];grad=[]
 for kind in ['regular','tie','extreme','switch']:
  x=t.randn(64,4,3,device=device,dtype=t.double)
  d=(x*(8 if kind=='extreme' else 1)).exp()
  n=d*t.randn_like(d)
  if kind=='tie': n=d.clone()
  if kind=='switch':d.fill_(1);n.fill_(0);n[:,0,1]=t.linspace(-1e-6,1e-6,64,device=device)
  n.requires_grad_();d.requires_grad_()
  combos=t.tensor(list(itertools.product(range(3),repeat=4)),device=device)
  def enum(u):return u[:,t.arange(4),combos].sum(-1)
  r=enum(n)/enum(d)
  for sign in [-1,1]:
   if device=='cuda':t.cuda.synchronize();t.cuda.reset_peak_memory_stats()
   start=time.perf_counter();q=solve(n,d,sign)
   err=float((q-sign*(sign*r).amax(1)).abs().max().detach())
   assert err<1e-9,err
   errors.append(dict(device=device,case=kind,sign=sign,error=err,ms=(time.perf_counter()-start)*1000,peak_bytes=t.cuda.max_memory_allocated() if device=='cuda' else 0))
   if kind=='regular':
    ok=t.autograd.gradcheck(lambda a,b:solve(a,b,sign),(n[:2],d[:2]),fast_mode=True)
    grad.append(dict(device=device,sign=sign,gradcheck=ok))
 return errors,grad
if __name__=='__main__':
 a,b=check('cpu');c,d=check('cuda')
 pd.DataFrame(a+c).to_csv(OUT/'fractional_solver_check.csv',index=False)
 pd.DataFrame(b+d).to_csv(OUT/'gradient_check.csv',index=False)
 print('PASS')
