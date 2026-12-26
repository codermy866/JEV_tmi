"""Fit one source-only scale per fold and seed. Freeze before outer prediction."""
import native_mil as n
import numpy as np,torch as t,pandas as pd
from pathlib import Path
from native_stats import scalar
from sampling_masks import masks,model
import hashlib
b=n.b
Base=n.MIL
class Capture(Base):
 def __init__(self,*args):
  super().__init__(*args)
  Capture.net=self
def run():
 n.MIL=Capture
 n.root=Path('private/amplitude')/hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
 X=t.tensor(np.load('private/projectedA.npy'),device='cuda')
 ix=next(masks(5))[1]
 rows=[]
 for c in b.centers:
  tr,te,x,_,off,*_=b.split(X,c,'outer')
  for seed in [17,29,43]:
   scale={}
   for method in ['fullvar','ABMIL','si_fullvar','kl_spatial','kl_spatial_si']:
    file=n.root/f'{c}_{seed}_{method}.npy'
    if not file.exists():
     n.root.mkdir(exist_ok=True,parents=True)
     tag='matched'+str(__import__('os').getpid())
     n.fit(x,tr,te,off,c,seed,method,tag)
     net=Capture.net
     with t.no_grad():
      def response(i):
       h=net.proj(x[i])
       return model(method,net.att(h).squeeze(-1),net.value(h).squeeze(-1))
      value=t.cat([response(i) for i in np.array_split(tr,16)]).std().item()
      check=response(te).cpu().numpy()
     with np.load(next(Path('private/mil').rglob(f'projectedA_all_{c}_{seed}_{method}.npz'))) as d:
      np.testing.assert_allclose(check,d['z']-d['off'],atol=.0005,rtol=.0005)
     np.save(file,value)
    scale[method]=float(np.load(file))
    with np.load(next(Path('private/mil').rglob(f'projectedA_all_{c}_{seed}_{method}.npz'))) as d:
     k=scale['fullvar']/scale[method]
     z=d['off']+k*(d['z']-d['off'])
     sub=d['off']+k*model(method,t.tensor(d['a']),t.tensor(d['v']),ix[te]).numpy()
     r=scalar(b.y[te],z)
     rows.append(dict(center=c,seed=seed,method=method,scale=k,**r,degradation=scalar(b.y[te],sub)['nll']-r['nll']))
 pd.DataFrame(rows).to_csv('results/sampling_final/amplitude_matched.csv',index=False)
if __name__=='__main__':run()
