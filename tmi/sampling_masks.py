"""All indexing in the original ten-frame coordinate system."""
import numpy as np,torch as t,pandas as pd
from sampling_operator import SamplingHead,METHODS
from pathlib import Path
import structured_base as b
from native_stats import scalar
from scipy.special import expit
out=Path('results/sampling_final')
def masks(k):
 rng=np.random.default_rng(100+k)
 p=rng.integers(0,10,(984,12,1))
 s=np.arange(10)
 window=rng.integers(0,11-k,(984,12,1))
 gap=rng.integers(0,k+1,(984,12,1))
 order=(s%2!=p%2)*10+s
 for name,ix in dict(random=rng.random((984,12,10)).argsort(-1)[...,:k],even=np.broadcast_to(np.floor((np.arange(k)+.5)*10/k).astype(int),(984,12,k)),window=window+np.arange(k),parity=order.argsort(-1)[...,:k],gap=np.arange(k)+(np.arange(k)>=gap)*(10-k),shift=(p+np.floor(np.arange(k)*10/k).astype(int))%10).items():
  yield name,t.tensor(np.sort(ix,axis=-1).copy())
def model(m,a,v,ix=None):
 if ix is not None:
  a=a.gather(-1,ix);v=v.gather(-1,ix)
 if m.startswith('uniform'):return v.mean((1,2))
 if m=='exact':return (a.softmax(-1)*v).sum(-1).mean(-1)
 if m=='temp':a=a/2
 w=a.flatten(1).softmax(1).view_as(a)
 if m.startswith('kl'):
  pool=SamplingHead(m).pool
  if ix is None:return pool(a,v)
  C=pool.sigma.float()[ix.unsqueeze(-1),ix.unsqueeze(-2)]
  delta=v-v[:,:1,:1]
  d=delta-(w*delta).sum((1,2),keepdim=True)
  d=d/d.abs().amax((1,2),keepdim=True).clamp_min(1e-30)
  logits=a
  for _ in range(12):
   logits=logits+(a-logits-2*d*((d*w).unsqueeze(-2)@C).squeeze(-2))/3
   w=logits.flatten(1).softmax(1).view_as(a)
 return (w*v).sum((1,2))
def run(m,mode):
 dest=Path('private/budgets')/(mode+'_'+m+'.csv')
 if dest.exists():return
 rows=[];diag=[];diff=[]
 for seed in [17,29,43]:
  data={k:t.empty((984,12,10) if k in ['a','v'] else (984,)) for k in ['a','v','off','z']}
  for c in b.centers:
   files=list(Path('private/mil').rglob(f'projectedA_{mode}_{c}_{seed}_{m}.npz'))
   if len(files)!=1:return
   with np.load(files[0]) as f:
    ids=f['ids']
    assert np.array_equal(ids,np.flatnonzero(b.groups==c))
    for key in data:data[key][ids]=t.from_numpy(f[key]).float()
  a,v,off,z=data.values()
  original=model(m,a,v)+off
  t.testing.assert_close(original,z,atol=3e-5,rtol=1e-5)
  z=z.numpy()
  for k in [10,8,6,5,4,3,2,1]:
   for strategy,ix in masks(k):
    sub=z if k==10 else (off+model(m,a,v,ix)).numpy()
    assert np.isfinite(sub).all()
    if k==5 and strategy=='random':diff.append(np.logaddexp(0,(1-2*b.y)*sub)-np.logaddexp(0,(1-2*b.y)*z))
    for c in b.centers:
     j=b.groups==c;y=b.y[j]
     q=sub[j];f=z[j]
     r=scalar(y,q)
     base=np.logaddexp(0,(1-2*y)*f).mean()
     rows.append(dict(mode=mode,method=m,seed=seed,center=c,k=k,strategy=strategy,**r,degradation=r['nll']-base,flip=np.mean((f>=0)!=(q>=0)),shift=np.abs(expit(f)-expit(q)).mean(),delta_sensitivity=r['sensitivity']-(f[y==1]>=0).mean()))
 np.save(dest.with_suffix('.npy'),diff)
 pd.DataFrame(rows).to_csv(dest,index=False)
 print(dest,flush=True)
if __name__=='__main__':
 Path('private/budgets').mkdir(exist_ok=True)
 for m in [*METHODS,'ABMIL','fullvar','uniform_reg','exact','entropy','global','fixed','fv5','l2','temp']:
  for mode in ('all','oct'):run(m,mode)
