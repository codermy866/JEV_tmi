from .stats import *
from scipy.stats import spearmanr
from scipy.optimize import minimize_scalar
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold,cross_val_predict
from decision_data import sample
import json
def audit(early=False):
 tab=[];strata=[];stress=[];scaled=[];reg=[];dist=[]
 ref=fetch(6)
 for m in list(history)+([] if early else [12,14,*range(17,27),40,42]):
  d=fetch(m);z=d['z'];good=z*(2*Y-1)>0
  q=d['K'];a=good.all(0);ok=good&((ref['z']*(2*Y-1))>0)
  def macro(x):return np.mean([np.nanmean(x[:,b.groups==c]) for c in b.centers]) if np.isfinite(x).any() else np.nan
  tab.append(dict(m=m,**{k:macro(d[k]) for k in ['att_g','att_drop','g_drop','within','between','entropy','att','top5','top10']},neff=avg(np.exp(d['entropy'])),err_conf=macro(np.where(good,np.nan,expit(abs(z)))),sd=macro(np.stack([np.full_like(z[j],0.)+np.mean([np.std(v[b.groups==c]) for c in b.centers]) for j,v in enumerate(z)])),margin=avg(z*(2*Y-1)),rho5=avg(d['rho'][:,:,4]),flip=avg(d['flip'][:,:,4]),miss=avg(d['miss'][:,:,4]),unstable=avg(~d['co'][:,:,4]),correct3=a.sum(),agreeK=(q[:,a].ptp(0)==0).mean() if hasattr(q,'ptp') else (np.ptp(q[:,a],0)==0).mean(),rankK=np.mean([spearmanr(q[j,a],q[j-1,a]).statistic for j in range(3)]) if np.std(q[:,a]) else np.nan,mean_correct=macro(np.where(good,q,np.nan)),common_dK=macro(np.where(ok,q-ref['K'],np.nan)),common_drho=macro(np.where(ok,d['rho'][:,:,4]-ref['rho'][:,:,4],np.nan))))
  for g in [0,1]:
   for l,h in zip([0,.25,.5,1,2],[.25,.5,1,2,np.inf]):
    ix=(Y==g)&good&(abs(z)>=l)&(abs(z)<h)
    if ix.any():strata.append(dict(m=m,label=g,lower=l,upper=h,n_seed_cases=ix.sum(),mean=q[ix].mean(),sd=q[ix].std(),ca5=(q[ix]<=5).mean()))
  for k in range(1,12):dist.append(dict(m=m,k=k,all_mass=avg(q==k),correct_only=macro(np.where(good,q==k,np.nan)),consistent=avg(d['consistent']==k)))
  if m not in [2,6,7,17,18,23,40]:continue
  group=np.broadcast_to(np.arange(984),z.shape)[good]
  base=np.column_stack([abs(z[good]),np.tile(Y,3).reshape(z.shape)[good],d['off'][good],abs(d['oct'][good]),pd.get_dummies(b.groups).values[group]])
  ext=np.column_stack([base,d['within'][good],d['between'][good],d['entropy'][good],d['att'][good]])
  for name,x in zip(['margin','adjusted','structure'],[base[:,:1],base,ext]):
   pred=cross_val_predict(ExtraTreesRegressor(n_estimators=60,min_samples_leaf=8,random_state=17),x,q[good],groups=group,cv=GroupKFold(5))
   reg.append(dict(m=m,features=name,mae=np.mean(abs(q[good]-pred)),r2=1-np.var(q[good]-pred)/q[good].var()))
  for j,s in enumerate(seeds):
   w,v,o,_=read(m,s)
   for kind in ['random','gap','window','shift','even','site']:
    sub=(d['oct'][j,:,None]-(w*v).sum(2))/(1-w.sum(2)) if kind=='site' else sample(w,v,5,kind,128)[0].T
    sub+=o[:,None]
    for c in b.centers:
     i=b.groups==c;delta=sub[i]-z[j,i,None]
     stress.append(dict(m=m,seed=s,center=c,kind=kind,flip=((sub[i]>=0)!=(z[j,i,None]>=0)).mean(),mae=abs(delta).mean(),rms=np.mean(delta**2)**.5,nll=np.logaddexp(0,sub[i]*(1-2*Y[i,None])).mean()))
   for c in b.centers:
    i=b.groups==c;y=Y[i];r=d['oct'][j,i];h=o[i]
    variants={'orig':(1,1),'prior':(0,1),'shuffle':(1,1)}
    if not early and m not in [2,7]:
     def sd(mm):return np.load(cache/f'projectedA_all_{c}_{s}_{mm}.npz')['sd'].item()
     variants['matched']=(sd(6)/sd(m),1)
     if m in [6,40]:
      mm=m if m==6 else json.loads((cache/f'lock_{c}.json').read_text())['selected']
      def loss(scale):
       a=[]
       for cc in b.centers:
        if c==cc:continue
        d0=inner[cc];a.append(np.logaddexp(0,d0['z']*scale*(1-2*Y[d0['ids']])).mean())
       return np.mean(a)
      inner={cc:dict(np.load(cache/f'inner_{c}_{cc}_{s}_{mm}.npz')) for cc in b.centers if cc!=c}
      variants['temperature']=(1,minimize_scalar(loss,bounds=(.05,10),method='bounded').x)
    for kind,(scale,temp) in variants.items():
     g=np.random.default_rng(s).permutation(len(y)) if kind=='shuffle' else np.arange(len(y))
     u=(2*y-1)[:,None,None]*(h[:,None,None]+v[i][g]*scale)*temp
     rho=worst(t.tensor(w[i][g]),t.tensor(u),[5]).numpy()
     scaled.append(dict(m=m,seed=s,center=c,kind=kind,scale=scale,temp_inverse=temp,ca5=(rho>0).mean(),rho=rho.mean(),**scalar(y,(h+r[g]*scale)*temp)))
 for name,x in zip(['phenomenon_summary','strata','conditional_regression','budget_distribution','sampling_stress','scale_controls'],[tab,strata,reg,dist,stress,scaled]):pd.DataFrame(x).to_csv(out/(name+'.csv'),index=False)
if __name__=='__main__':audit('early' in sys.argv)
