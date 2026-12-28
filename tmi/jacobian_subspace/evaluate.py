from .intervention import *
from decision_data import masks
from native_stats import scalar
from observation_sufficiency.solver import certify
from scipy.stats import rankdata
from functools import lru_cache
Y=b.y.astype(int)
@lru_cache(None)
def mask(kind):
 if kind=='site':return (1-t.eye(12,dtype=t.double)).repeat_interleave(10,1)[None].expand(984,-1,-1)
 return masks(5,kind,128,device='cpu').transpose(0,1).flatten(2).contiguous()
def sample(w,v,o,kind):
 a=t.tensor(np.stack([w,w*v],-1).reshape(len(o),120,2))
 y=mask(kind).bmm(a).numpy();return o[:,None]+y[:,:,1]/y[:,:,0]
def run():
 rows=[];sampling=[];pert=[];types=[];scales=[]
 for tag in tags:
  for m in ([*hist,*one[1:],*two] if tag==tags[0] else core):
   ds=[]
   for s in seeds:
    w,v,o=load(m,s,tag);z=(w*v).sum((1,2));f=z+o
    g=w*(v-z[:,None,None]);u,h=split(t.from_numpy(g))
    E=lambda x:x.square().sum((1,2)).numpy()
    wi,be=E(u),E(h);tot=wi+be;eta=be/np.maximum(tot,1e-30)
    wrong=(o>=0)!=Y;ok=(f>=0)==Y
    L=lambda f:np.logaddexp(0,(1-2*Y)*f)
    entropy=-(w*np.log(w)).sum((1,2))
    co=certify(t.from_numpy(w),t.from_numpy(np.where(f>=0,1,-1)[:,None,None]*(v+o[:,None,None])))[0][:,4].numpy()
    sta=co&~ok
    d=dict(f=f,o=o,z=z,total=tot,within=wi,between=be,eta=eta,expected=tot*108/119,gap=tot*108/119-wi,normalized=(eta-11/119)*(tot>0),margin=(2*Y-1)*f,entropy=entropy,effective=np.exp(entropy),stable=sta,base_error=wrong,ok=ok)
    for kind in (['full','random','window','gap','shift','site'] if m in core else ['random']):
     sub=f[:,None] if kind=='full' else sample(w,v,o,kind)
     delta=np.logaddexp(0,(1-2*Y[:,None])*sub)-L(f)[:,None]
     harm=delta.clip(0).mean(1)
     if kind=='random':d['H']=harm
     if m not in core:continue
     for c in b.centers:
      i=b.groups==c;lab=Y[i];x=sub[i].T;n=lab.sum()
      auc=((rankdata(x,axis=1)*lab).sum(1)-n*(n+1)/2)/(n*(len(lab)-n))
      sampling.append(dict(tag=tag,m=m,s=s,c=c,kind=kind,reps=len(x),auc=auc.mean(),nll=np.logaddexp(0,x*(1-2*lab)).mean(),H=harm[i].mean(),flip=((x>=0)!=(f[i]>=0)).mean(),persistent_FN=((x[:,lab==1]<0).all(0)&(f[i][lab==1]<0)).mean()))
    if tag==tags[0] and m not in ['Clinical']:
     for (name,r),a in perturb(w,v,o,g).items():
      if name=='within' and r==.1:d['delta']=a['actual']
      for c in b.centers:
       pert.append(dict(m=m,s=s,c=c,r=r,direction=name,**{k:v0[b.groups==c].mean() for k,v0 in a.items()}))
    for c in b.centers:
     i=b.groups==c
     rows.append(dict(tag=tag,m=m,s=s,c=c,**scalar(Y[i],f[i]),oct_sd=z[i].std(),correction=ok[i&wrong].mean(),damage=(~ok[i&~wrong]).mean(),stableFN=sta[i&(Y==1)].mean(),**{k:x[i].mean() for k,x in d.items() if k not in ['f','ok','base_error']}))
     if tag==tags[0] and m in one+two:
      def sd(mm):return float(np.load(P/f'fit_{c}_{s}_{mm}.npz')['sd'])
      q=sd('R4')/sd(m);ff=o+q*z
      scales.append(dict(m=m,c=c,s=s,scale=q,**scalar(Y[i],ff[i]),within=wi[i].mean()*q*q,between=be[i].mean()*q*q,correction=((ff>=0)==Y)[i&wrong].mean(),change=d['delta'][i].mean()*q))
    for name,j in [('correct',ok),('wrong',~ok),('corrected',wrong&ok),('remaining',wrong&~ok),('damaged',~wrong&~ok)]:
     if j.sum()>=10:types.append(dict(tag=tag,m=m,s=s,group=name,n=j.sum(),**{k:d[k][j].mean() for k in ['within','between','eta','margin','H']}))
    ds.append(d)
   np.savez(P/f'stats_{tag}_{m}.npz',**{k:np.stack([d[k] for d in ds]) for k in ds[0]})
   print(tag,m,flush=True)
 df=pd.DataFrame(rows);df.to_csv(D/'detail.csv',index=False)
 q=df.groupby(['tag','m']);summ=q.mean(numeric_only=True).drop(columns='s')
 summ.to_csv(D/'summary.csv')
 df.groupby(['tag','m','c']).mean(numeric_only=True).to_csv(D/'centers.csv')
 for name,a in [('perturbations',pert),('sampling',sampling),('groups',types),('matched_scale',scales)]:pd.DataFrame(a).to_csv(D/(name+'.csv'),index=False)
 summ.loc['projectedA'].loc[list(hist),['auc','ap','nll','brier','H','stable']].to_csv(D/'Table1.csv')
 summ.loc['projectedA'].loc[['R0','R1','R2','R3','R6','Batch','R9','R10','R11']+one+two].to_csv(D/'Table2.csv')
 pd.DataFrame(sampling).groupby(['tag','m','kind']).mean(numeric_only=True).drop(columns='s').to_csv(D/'Table3.csv')
if __name__=='__main__':run()
