"""Fixed external controls and strictly nested source-selection runs."""
import native_mil as n, torch as t, numpy as np,sys,os,hashlib,pandas as pd
from pathlib import Path
from native_stats import scalar
from sampling_operator import SamplingHead
from jev_interval import pool,penalty
b=n.b
class Head(n.MIL):
 def __init__(self,d,m):
  super().__init__(d,'ABMIL' if m.startswith(('beta','lam','weighted','fixed2','fixed3')) else m)
  self.name=m
  if m.startswith('beta'):self.alt=SamplingHead('si_fullvar',beta=float(m[4:]))
  if m.startswith('lam'):self.alt=SamplingHead('kl_spatial',strength=float(m[3:]),steps=24)
 def forward(self,x,y,offset,g,teacher=None):
  if not self.name.startswith(('weighted','beta','lam','fixed2','fixed3')):return super().forward(x,y,offset,g,teacher)
  h=self.proj(x);a=self.att(h).squeeze(-1);v=self.value(h).squeeze(-1)
  if hasattr(self,'alt'):z,r=self.alt(a,v)
  else:
   w,z=pool(a,v)
   if self.name=='weighted':
    d=(1-(t.nn.functional.normalize(x[:,:,:-1],dim=-1)*t.nn.functional.normalize(x[:,:,1:],dim=-1)).sum(-1)).clamp_min(0)
    r=penalty(w,v,z,'weighted',(-d/Head.scale).softmax(-1),None)
   else:
    q=(120*w*(v-z[:,None,None])).flatten(1)
    perm=t.randperm(120,generator=t.Generator().manual_seed(int(self.name[-1])))
    r=.1*q[:,perm].reshape_as(v).var(-1,unbiased=False).mean()
  return offset+z,r
def data(tag):
 return b.loadX() if tag=='jev' else t.tensor(np.load('private/'+tag+'.npy'),device='cuda',dtype=t.float32)
def main():
 stage=sys.argv[1]
 n.MIL=Head
 if stage=='external':
  from native_external import External
  n.MIL=External
 tags=sys.argv[2:] or ['projectedA']
 for tag in tags:
  X=data(tag)
  for c in b.centers:
   if stage=='inner':
    candidates=['fullvar']+['beta'+i for i in '.001 .003 .01 .03 .1 .3'.split()]+['lam'+i for i in '.1 .3 1 3'.split()]
    selection=candidates
    rows=[]
    for seed in [17,29,43]:
     for held in b.centers:
      if held==c:continue
      tr,te,x,_,off,*_=b.split(X,c,held)
      for m in selection:
       key='inner'+held
       n.fit(x,tr,te,off,c,seed,m,key)
       with np.load(n.root/f'{key}_{c}_{seed}_{m}.npz') as f:
        rows.append(dict(outer=c,source=held,seed=seed,method=m,**scalar(b.y[te],f['z'])))
      del x
     df=pd.DataFrame(rows)
     if seed==17:
      order=df.groupby('method').mean(numeric_only=True).sort_values(['auc','nll'],ascending=[False,True]).index
      selection=['fullvar']+[next(m for m in order if m.startswith(k)) for k in ['beta','lam']]
     df.to_csv(f'results/sampling_final/source_{c}.csv',index=False)
    continue
   tr,te,x,_,off,*_=b.split(X,c,'outer')
   if stage=='extra':
    u=t.nn.functional.normalize(x[tr],dim=-1)
    Head.scale=(1-(u[:,:,:-1]*u[:,:,1:]).sum(-1)).clamp_min(0).median().clamp_min(1e-6)
    del u
   methods={'extra':'weighted fixed2 fixed3','external':'ACMIL RRTMIL DGRMIL','cross':'ABMIL uniform_reg fullvar exact entropy si_fullvar kl_spatial kl_spatial_si global_matched'}[stage]
   for m in methods.split():
    for mode in ['oct','all']:
     for seed in n.s.SEEDS:n.fit(x,tr,te,off if mode=='all' else t.zeros_like(off),c,seed,m,tag+'_'+mode)
   del x
  del X
if __name__=='__main__':
 for tag in sys.argv[2:] or ['projectedA']:
  path=b.BASE/'frame_hidden.npy' if tag=='jev' else Path('private',tag+'.npy')
  sha=hashlib.sha256()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(2**22),b''):sha.update(block)
  os.environ['SF_BASE']+=sha.hexdigest()+hashlib.sha256(Path('native_external.py').read_bytes()).hexdigest()
 n.root=n.root.parent/('sf_'+sys.argv[1]+'_'+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10])
 main()
