from .evaluate import *
from sampling_stats import W,boot,interval,adjust
from scipy.optimize import minimize
import sys
main='projectedA'
tags=[main]+[x for x in ['towerA','mirageB','dinov2B','jev','visionfmB'] if list(cache.glob(x+'_all*'))]
def avg(x):return np.mean([x[:,b.groups==c].mean() for c in b.centers])
def apdraw(z):
 a=0
 for c,w in W.items():
  j=b.groups==c
  for v in z[:,j]:
   i=np.argsort(-v);y=Y[j][i];ends=np.r_[np.diff(v[i])!=0,True]
   # Resample within each class, preserving tied score blocks.
   for l in range(0,len(w),1000):
    if not isinstance(a,np.ndarray):a=np.zeros(len(w))
    u=w[l:l+1000][:,i];n=u.cumsum(1)[:,ends];tp=(u*y).cumsum(1)[:,ends]
    a[l:l+1000]+=(tp/n.clip(1)*np.diff(tp,prepend=0,axis=1)).sum(1)/y.sum()/15
 return a
def draws(d,full):
 z=d['z'];bad=(z>=0)!=Y
 h=dict(auc=boot(z))
 vals=dict(ca5=d['ca'][:,:,4])
 if full:
  h['ap']=apdraw(z)
  vals.update(nll=np.logaddexp(0,z*(1-2*Y)),brier=(expit(z)-Y)**2,K=d['K'],stable=bad&d['co'][:,:,4])
 for k,x in vals.items():h[k]=sum(w@x[:,b.groups==c].mean(0)/w.shape[1] for c,w in W.items())/5
 return h
def fitcal(y,z):
 def f(u):
  h=u[0]*z+u[1]
  return np.logaddexp(0,h*(1-2*y)).mean(),np.array([(expit(h)-y)@z,(expit(h)-y).sum()])/len(y)
 return minimize(f,[1,0],jac=True).x
def process(early=False):
 rows=[];curve=[];budget=[];ci=[];pairs=[]
 for tag,mode in [(a,'all') for a in tags]+([] if early else [(main,'oct')]):
  primary=tag==main and mode=='all'
  ms=list(history) if early else [40,6,2,*range(12,31),36,37,38,42] if mode=='oct' else list(history)+[*range(12,31),36,37,38,42,40] if primary else [2,4,6,7,12,14,40,23]
  if early and not primary:continue
  ref=fetch(6,tag,mode,primary)
  stats={};means={}
  for m in ms:
   d=fetch(m,tag,mode,primary);z=d['z'];assert np.isfinite(z).all()
   key=dict(tag=tag,mode=mode,m=m)
   bad=(z>=0)!=Y;both=~bad&((ref['z']>=0)==Y)
   for j,c in enumerate(b.centers):
    i=b.groups==c;y=Y[i]
    for s,seed in enumerate(seeds):
     v=z[s,i];sl,it=fitcal(y,v);ca=d['ca'][s,i,4];stable=d['co'][s,i,4]&bad[s,i]
     a=dict(**key,seed=seed,center=c,n=len(y),pos=sum(y),neg=sum(1-y),**scalar(y,v),slope=sl,intercept=it,ca5=ca.mean(),retention=ca.mean()/(1-bad[s,i].mean()),positive_ca5=ca[y==1].mean(),stableFN=stable[y==1].mean(),stable=stable.mean(),K=d['K'][s,i].mean(),common_ca=ca[both[s,i]].mean(),common_ref=ref['ca'][s,i,4][both[s,i]].mean(),oct_sd=d['oct'][s,i].std(),boundary=d['boundary'][s,i].sum())
     if primary:a.update(random_flip=d['flip'][s,i,4].mean(),auc5=d['auc'][s,4,j],nll5=d['sub_nll'][s,i,4].mean())
     rows.append(a)
   means[m]=pd.DataFrame(rows[-15:]).mean(numeric_only=True)
   for k in range(10):
    r=dict(**key,k=k+1,ca=avg(d['ca'][:,:,k]),uncertified=avg(~d['co'][:,:,k]),stable=avg(bad&d['co'][:,:,k]),rho=avg(d['rho'][:,:,k]))
    if primary:r.update(draws=reps_for(m) if k<9 else 1,flip=avg(d['flip'][:,:,k]),miss=avg(d['miss'][:,:,k]),mc_ca=avg(d['mc'][:,:,k]),nll=avg(d['sub_nll'][:,:,k]),auc=d['auc'][:,k].mean())
    curve.append(r)
   for k in range(1,12):budget.append(dict(**key,K=k,mass=avg(d['K']==k),consistent_mass=avg(d['consistent']==k)))
   if not early and mode=='all' and (primary or m in [40,6]):
    stats[m]=draws(d,primary and m in [6,40,2,*range(17,27)])
    for name,x in stats[m].items():ci.append(dict(**key,metric=name,estimate=means[m][name],low=np.quantile(x,.025),high=np.quantile(x,.975)))
    print(tag,m,flush=True)
  def compare(f,a,r,names):
   for name in names.split():
    v=interval(stats[a][name]-stats[r][name])
    pairs.append(dict(tag=tag,family=f,m=a,ref=r,metric=name,delta=means[a][name]-means[r][name],**v,**({f'NI{x}':v['low']>-x for x in [.005,.01,.02]} if name=='auc' else {})))
  if not early and mode=='all':
   compare('D',40,6,'auc ca5')
   if primary:
    for m in [40,*range(17,27)]:
     compare('A',m,6,'auc ap brier nll');compare('B',m,6,'ca5 K stable')
    for m in [12,13,14,15,16,27,28,29,30,36,37,42]:compare('C',40,m,'auc ca5')
    compare('exploratory',40,38,'auc ca5')
 df=pd.DataFrame(rows);keys=['tag','mode','m'];c=df.groupby(keys+['center']).mean(numeric_only=True).drop(columns='seed')
 h=c.groupby(level=keys).mean().drop(columns=['n','pos','neg'])
 h['worst_auc']=c.auc.groupby(level=keys).min();h['worst_nll']=c.nll.groupby(level=keys).max()
 h['seed_sd']=df.groupby(keys+['seed']).auc.mean().groupby(level=keys).std()
 if early:
  h.to_csv(out/'historical_review.csv');return
 df.to_csv(out/'detail.csv',index=False);c.to_csv(out/'centers.csv');h.to_csv(out/'summary.csv')
 h.loc[(main,'all')].to_csv(out/'ablation.csv')
 h.reset_index().query('mode=="all" and m in [2,4,6,7,12,14,40,23]').to_csv(out/'backbone_comparison.csv',index=False)
 p=pd.DataFrame(curve);p.to_csv(out/'budget_curve.csv',index=False)
 p[keys+['k','ca','stable']].to_csv(out/'certified_accuracy.csv',index=False)
 p.dropna(subset=['flip']).to_csv(out/'random_vs_worst.csv',index=False)
 pd.DataFrame(budget).to_csv(out/'minimum_budget.csv',index=False)
 pd.DataFrame(ci).to_csv(out/'confidence_intervals.csv',index=False)
 pd.concat([adjust(x) for _,x in pd.DataFrame(pairs).groupby('family')]).to_csv(out/'paired_bootstrap.csv',index=False)
if __name__=='__main__':process('early' in sys.argv)
