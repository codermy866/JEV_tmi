from pathlib import Path
import numpy as np,pandas as pd,torch as t
import structured_base as b
from scipy.special import softmax,expit
out=Path('results/decision_sensitivity')
old=Path('private/history')
versions=pd.read_csv('results/sampling_final/training_manifest.csv').set_index(['tag','mode','center','seed','method']).version
def load(m,seed,mode='all',tag='projectedA'):
 a,v=np.empty((2,984,12,10));off,z=np.empty((2,984))
 for c in b.centers:
  if m.startswith(('M','B','D','N','F','X')):
   p=Path('private/ds')/f'{tag}_{mode}_{c}_{seed}_{m}.npz'
  else:
   p,=[p for d in [old/'mil',*old.glob('sf_*')] for p in d.rglob(f'{tag}_{mode}_{c}_{seed}_{m}.npz')]
  with np.load(p) as f:
   if old in p.parents:assert str(f['version'])==versions[tag,mode,c,seed,m]
   i=f['ids'];assert np.array_equal(i,np.flatnonzero(b.groups==c))
   for x,key in zip([a,v,off,z],['a','v','off','z']):x[i]=f[key]
 w=softmax(a.reshape(984,-1),axis=1).reshape(a.shape)
 if m in ['uniform_reg','uniform','M16','B16']:w.fill(1/120)
 if m=='exact':w=softmax(a,axis=-1)/12
 r=(w*v).sum((1,2))
 np.testing.assert_allclose(r+off,z,atol=5e-5,rtol=1e-5)
 return w,v,r,off
def masks(k,kind,n=100,device='cuda',draw=0):
 gen=t.Generator(device=device).manual_seed(1827+k+1000*draw)
 def rand():return t.rand((n,984,12,1),generator=gen,device=device)
 i=t.arange(10,device=device)
 if kind=='random':rank=t.rand((n,984,12,10),generator=gen,device=device)
 if kind=='window':rank=((i<(rand()*0)) if False else (i-(rand()*(11-k)).floor())%10)
 if kind=='shift':rank=((i-(rand()*10).floor())*k)%10+i*.001
 if kind=='gap':
  s=(rand()*(k+1)).floor()
  return ((i<s)|(i>=s+10-k)).double()
 if kind=='even':return t.isin(i,((t.arange(k,device=device)+.5)*10/k).long()).expand(1,984,12,10).double()
 if kind=='parity':rank=(i%2!=(rand()>.5))*10+i
 if kind=='shift':
  base=((t.arange(k,device=device)*10)/k).floor().long()
  return t.isin((i-(rand()*10).long())%10,base).double()
 return t.zeros_like(rank,dtype=t.float64).scatter_(-1,rank.topk(k,largest=False).indices,1)
def sample(w,v,k,kind,n=100):
 m=masks(k,kind,n).flatten(2)
 h=t.tensor(np.stack([w,w*v],-1).reshape(984,120,2),device='cuda')
 d,x=(m.transpose(0,1).bmm(h).transpose(0,1)).cpu().numpy().transpose(2,0,1)
 return x/d,d*10/k
