import decision_train as trn
from decision_train import *
def teachers(X,c,valid):
 # OCT-only teachers. No held-center patient enters preprocessing or supervision.
 importance=np.zeros((984,12,10))
 for h in b.centers:
  if h in [c,valid]:continue
  train=np.flatnonzero(~np.isin(b.groups,[c,h,valid]));test=np.flatnonzero(b.groups==h)
  sd,mu=t.std_mean(X[train],dim=(0,1,2))
  x=((X-mu)/sd.clamp_min(1e-5)).clamp(-6,6)
  tag='teacher'+valid+h
  z=fit(x,train,test,t.zeros(984,device='cuda'),tag,c,'oct',17,6,'M06')
  del x
  with np.load(cache/f'{tag}_oct_{c}_17_M06.npz') as f:
   w=softmax(f['a'].astype(float).reshape(len(test),120),axis=1).reshape(-1,12,10)
   v=f['v'];r=(w*v).sum((1,2),keepdims=True)
   d=-w*(v-r)/(1-w)
   sign=1-2*b.y[test,None,None]
   importance[test]=np.maximum(0,np.logaddexp(0,sign*(r+d))-np.logaddexp(0,sign*r))
 src=~np.isin(b.groups,[c,valid])
 return t.tensor(importance/max(importance[src].mean(),1e-9),device='cuda',dtype=t.float32)
def run():
 trn.signature=Path(trn.__file__).read_bytes()+Path(__file__).read_bytes()+Path('private/logs/hash').read_bytes()+b.y.tobytes()+b'47b569c'
 X=t.tensor(np.load('private/projectedA.npy'),device='cuda')
 records=[]
 for j,c in enumerate(b.centers):
  for valid in [b.centers[(j+1)%5],'outer']:
   teacher=teachers(X,c,valid)
   tr,te,x,_,off,*_=b.split(X,c,valid)
   for m in [6,11,103,104,105,106,108,109,110]:
    if valid=='outer' and m in [6,11]:continue
    for mode in (['all'] if valid!='outer' else ['all','oct']):
     for seed in (seeds if valid=='outer' else [17,29]):
      tag='projectedA' if valid=='outer' else 'confirm'
      name=f'D{m%100:02d}' if m>=100 else ('D00' if m==6 else 'D01')
      z=fit(x,tr,te,off if mode=='all' else t.zeros_like(off),tag,c,mode,seed,m,name,teacher=teacher if m>=108 else None)
      if valid!='outer':
       records.append(dict(outer=c,held=valid,seed=seed,method=name,**scalar(b.y[te],z)))
   del x
 pd.DataFrame(records).to_csv(out/'source_spatial.csv',index=False)
if __name__=='__main__':run()
