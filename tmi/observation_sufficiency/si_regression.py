from .conditional_eval import *
from sklearn.model_selection import GroupKFold,cross_val_predict
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import rankdata
def runreg():
 d=get(5);z=d['z'];ok=z*(2*Y-1)>0;idx=np.broadcast_to(np.arange(984),z.shape)[ok];target=d['K'][ok]
 basic=np.column_stack([abs(z[ok]),Y[idx],d['off'][ok],abs(d['oct'][ok]),pd.get_dummies(b.groups).values[idx]])
 x=np.column_stack([basic,d['within'][ok],d['between'][ok],d['entropy'][ok],d['peak'][ok]])
 rows=[]
 for name,features in [('margin',x[:,:1]),('adjusted',basic),('structure',x)]:
  pred=cross_val_predict(ExtraTreesRegressor(n_estimators=60,min_samples_leaf=8,random_state=17),features,target,groups=idx,cv=GroupKFold(5))
  truth=np.zeros_like(z);fit=truth.copy();truth[ok]=target;fit[ok]=pred
  def measure(ix):
   a=truth[:,ix].transpose(1,0,2).reshape(len(ix),-1);v=fit[:,ix].transpose(1,0,2).reshape(len(ix),-1)
   valid=a>0
   def mean(x):return (valid*x).sum(1)/valid.sum(1)
   l=(a-v)**2
   def ranks(q):
    r=rankdata(np.where(valid,q,np.inf),axis=1)
    return r-mean(r)[:,None]
   p=ranks(a);q=ranks(v)
   return np.array([1-mean(l)/(mean(a*a)-mean(a)**2),mean(abs(a-v)),mean(p*q)/(mean(p*p)*mean(q*q))**.5])
  groups=[np.flatnonzero((b.groups==c)&(Y==k)) for c in b.centers for k in [0,1]]
  rng=np.random.default_rng(42);draws=[]
  for _ in range(100):
   draws.append(measure(np.concatenate([rng.choice(i,(100,len(i))) for i in groups],1)))
  for k,point,dist in zip(['R2','MAE','Spearman'],measure(np.arange(984)[None]),np.concatenate(draws,1)):
   rows.append(dict(features=name,metric=k,value=point.item(),low=np.quantile(dist,.025),high=np.quantile(dist,.975)))
 pd.DataFrame(rows).to_csv(dest/'regression.csv',index=False)
if __name__=='__main__':runreg()
