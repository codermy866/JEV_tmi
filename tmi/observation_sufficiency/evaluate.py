from .data import *
from .solver import *
from decision_data import masks
from scipy.stats import rankdata
from native_stats import scalar
from sklearn.linear_model import LogisticRegression
Y=b.y.astype(int)
def corr(x,y):
 x=rankdata(x.reshape(len(x),-1),axis=1);y=rankdata(y.reshape(len(y),-1),axis=1)
 x-=x.mean(1,keepdims=True);y-=y.mean(1,keepdims=True)
 return np.divide((x*y).sum(1),np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),out=np.full(len(x),np.nan),where=(x*x).sum(1)*(y*y).sum(1)>0)
def compute(m,seed,tag='projectedA',mode='all',reps=128):
 dest=cache/f'eval-{tag}-{mode}-{seed}-{m}-{reps}.npz'
 if dest.exists():
  with np.load(dest) as f:assert f['ca'].shape==(984,10)
  return
 w,v,o,sd=read(m,seed,tag,mode)
 r=(w*v).sum((1,2));z=o+r;pred=np.where(z>=0,1,-1)
 W,V,O,y=[t.tensor(x,device='cuda',dtype=t.double) for x in (w,v,o,2*Y-1)]
 u=y[:,None,None]*(V+O[:,None,None])
 ca,edge=certify(W,u);co,ed=certify(W,t.tensor(pred,device='cuda')[:,None,None]*(V+O[:,None,None]))
 rho=worst(W,u,list(range(1,11)))
 assert (rho.diff()>=-1e-9).all() and ((ca==(rho>0))|edge).all()
 assert not ca.diff().logical_and(ca[:,:-1]).any()
 ca=ca.cpu().numpy();co=co.cpu().numpy()
 a=abs(w*(v-r[:,None,None]));de=a/(1-w)
 data=dict(z=z,off=o,oct=r,ca=ca,co=co,rho=rho.cpu().numpy(),boundary=(edge|ed).cpu().numpy(),K=11-ca.sum(1),consistent=11-co.sum(1),entropy=-(w*np.log(w)).sum((1,2)),att=w.max((1,2)),sd=sd,within=v.var(2).mean(1),between=v.mean(2).var(1),att_g=corr(w,a),att_drop=corr(w,de),g_drop=corr(a,de))
 sortedw=np.sort(w.reshape(984,-1))
 for k in (5,10):data['top'+str(k)]=sortedw[:,-k:].sum(1)
 if reps:
  flips=[];extra=[];auc=[];mc=[];miss=[]
  for k in range(1,11):
   sub=[]
   for j in range(0,reps if k<10 else 1,128):
    mask=masks(k,'random',128 if k<10 else 1,draw=j//128)
    h=mask.flatten(2).transpose(0,1).bmm(t.stack([W,W*V],-1).reshape(984,120,2))
    sub.append((h[...,1]/h[...,0]).T.cpu().numpy()+o)
   sub=np.concatenate(sub)
   flip=(sub>=0)!=(z>=0)
   assert not (flip & co[:,k-1]).any()
   flips.append(flip.mean(0));miss.append(~flip.any(0)&~co[:,k-1])
   extra.append(np.logaddexp(0,sub*(1-2*Y)).mean(0))
   mc.append(((sub*(2*Y-1))>0).all(0))
   auc.append([])
   for c in b.centers:
    i=b.groups==c;lab=Y[i];n=sum(lab)
    auc[-1].append(((rankdata(sub[:,i],axis=1)*lab).sum(1)-n*(n+1)/2).mean()/(n*(len(lab)-n)))
  data.update(flip=np.stack(flips,1),sub_nll=np.stack(extra,1),mc=np.stack(mc,1),miss=np.stack(miss,1),auc=np.array(auc))
 tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,**data);tmp.replace(dest)
 print('EVAL',m,seed,tag,reps,flush=True)
def reps_for(m):return 512 if m in [2,6,40] else 128
def evaluate(ms,tag='projectedA',mode='all',random=True):
 for m in ms:
  for s in seeds:compute(m,s,tag,mode,reps_for(m) if random else 0)
def fetch(m,tag='projectedA',mode='all',random=True):
 rows=[]
 for s in seeds:
  with np.load(cache/f'eval-{tag}-{mode}-{s}-{m}-{reps_for(m) if random else 0}.npz') as f:rows.append(dict(f))
 return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
if __name__=='__main__':evaluate(list(history))
