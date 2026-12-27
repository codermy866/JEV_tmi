from .evaluate import *
from .structured_window_solver import window
from torch.nn.functional import softplus
from functools import lru_cache
import sys
dest=Path('results/selective_invariance')
root=Path('private/si')
hist={0:0,1:1,2:2,3:4,4:5,5:6,6:7,7:8,8:10,9:17,11:12,12:13,41:39,42:33,43:23,44:40,45:36,46:3,47:9}
@lru_cache(None)
def mask(k,j):
 return masks(k,'random',128,draw=j).flatten(2).transpose(0,1).contiguous()
def metrics(w,v,o,y,ks,reps,geo=True):
 z=(w*v).sum((1,2));f=o+z;sg=t.where(f>=0,1.,-1.)
 u=y[:,None,None]*(v+o[:,None,None]);base=y*o
 ca,edge=certify(w,u);co,_=certify(w,sg[:,None,None]*(v+o[:,None,None]))
 rho=worst(w,u,ks)
 octmin=rho-base[:,None]
 dm=softplus(-rho)-softplus(-base[:,None])
 assert not (((dm<0)!=(octmin>0))&(octmin.abs()>1e-9)).any()
 d=y[:,None,None]*w*(v-z[:,None,None])/(1-w)
 out=dict(z=f,off=o,oct=z,D=softplus(-y*f)-softplus(-base),margin=y*z,entropy=-(w*w.log()).sum((1,2)),neff=(-(w*w.log()).sum((1,2))).exp(),peak=w.amax((1,2)),top=w.flatten(1).topk(5).values.sum(1),within=v.var(2).mean(1),between=v.mean(2).var(1),positive=(d>0).sum((1,2)),negative=(d<0).sum((1,2)),posmass=d.relu().sum((1,2)),negmass=(-d).relu().sum((1,2)),direction=d.sign().to(t.int8),siteagree=(d.sign()==d.sign().roll(1,1)).double().mean((1,2)),ca=ca,co=co,K=11-ca.sum(1),rho=rho,coc=octmin>1e-12,coc01=octmin>.1,dmax=dm)
 H=t.stack([w,w*v],-1).reshape(len(z),120,2)
 curves=[]
 for k in ks:
  if k==10:sub=f[:,None]
  else:
   a=t.cat([mask(k,j).bmm(H) for j in range(reps//128)],1)
   sub=o[:,None]+a[:,:,1]/a[:,:,0]
  diff=softplus(-y[:,None]*sub)-softplus(-y*f)[:,None]
  h=diff.relu().mean(1);g=(-diff).relu().mean(1)
  assert (h-g-diff.mean(1)).abs().max()<1e-10
  flips=(sub>=0)!=(f>=0)[:,None]
  curves.append(t.stack([h,g,h-g,1-(h-g).abs()/(h+g).clamp_min(1e-15),flips.double().mean(1),~flips.any(1)&~co[:,k-1]],1))
 for key,a in zip(['harm','benefit','net','cancel','flip','miss'],t.stack(curves,1).unbind(2)):out[key]=a
 if geo:
  up=sg[:,None,None]*(v+o[:,None,None])
  for name in ['window','gap']:
   out[name]=window(w,up,5,name=='gap')<=0
   out[name+'rho']=window(w,u,5,name=='gap')
  out['site']=(((w*up).sum((1,2))[:,None]-(w*up).sum(2))<=0).any(1)
  out['even']=((w*up)[:,:,1::2].sum((1,2))<=0)
  ix=t.randperm(120,generator=t.Generator().manual_seed(721))
  out['randomgroup']=~certify(*[a.flatten(1)[:,ix].reshape_as(w) for a in (w,up)])[0][:,4]
 return {k:a.detach().cpu().numpy() for k,a in out.items()}
def run(m,s,tag='projectedA',mode='all'):
 file=root/f'eval_{tag}_{mode}_{s}_{m}.npz'
 if file.exists():
  assert np.isfinite(np.load(file)['z']).all();return
 if m in hist and (tag=='projectedA' or m in [2,3,5,6,11]):
  w,v,o,_=read(hist[m],s,tag,mode)
 else:
  w,v=np.empty((2,984,12,10));o=np.empty(984)
  for c in b.centers:
   with np.load(root/f'{tag}_{mode}_{c}_{s}_{m}.npz') as a:
    i=a['ids'];assert np.array_equal(i,np.flatnonzero(b.groups==c))
    w[i],v[i],o[i]=a['w'],a['v'],a['off']
    np.testing.assert_allclose((w[i]*v[i]).sum((1,2))+o[i],a['z'],atol=1e-5)
 r=512 if m in [5,6,7,9,50,51] and tag=='projectedA' else 128
 a=metrics(*[t.tensor(x,dtype=t.double,device='cuda') for x in [w,v,o,2*Y-1]],list(range(1,11)),r)
 tmp=file.with_suffix('.tmp.npz');np.savez(tmp,**a);tmp.replace(file);print(file.stem,flush=True)
def get(m,tag='projectedA',mode='all'):
 a=[dict(np.load(root/f'eval_{tag}_{mode}_{s}_{m}.npz')) for s in seeds]
 return {k:np.stack([x[k] for x in a]) for k in a[0]}
if __name__=='__main__':
 for m in hist:
  for s in seeds:run(m,s)
