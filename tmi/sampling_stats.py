from native_stats import b,scalar
import numpy as np,pandas as pd
from pathlib import Path
from scipy.special import expit
from collections import defaultdict
out=Path('results/sampling_final')
Y=b.y.astype(int)
W={}
for j,c in enumerate(b.centers):
 y=Y[b.groups==c]
 rng=np.random.default_rng(721+j)
 w=np.zeros((10000,len(y)))
 for l in (0,1):
  i=np.where(y==l)[0]
  w[:,i]=rng.multinomial(len(i),np.ones(len(i))/len(i),size=len(w))
 W[c]=w
def boot(z):
 d=0
 for c,w in W.items():
  i=b.groups==c;y=Y[i];v=z[:,i];pos=y==1
  a=v[:,pos,None]-v[:,None,~pos]
  d=d+((w[:,pos]@((a>0)+.5*(a==0)).mean(0))*w[:,~pos]).sum(1)/(pos.sum()*(~pos).sum())
 return d/5
def interval(x):
 return dict(low=np.quantile(x,.025),high=np.quantile(x,.975),p=min(1,2*(1+min(sum(x<=0),sum(x>=0)))/10001))
def adjust(df):
 df=df.sort_values('p').copy()
 df['holm']=np.minimum(1,np.maximum.accumulate(df.p.to_numpy()*np.arange(len(df),0,-1)))
 return df
def run():
 records=[];cost=[];pred={};manifest=[]
 for root in [Path('private/mil'),*Path('private').glob('sf_*')]:
  for file in root.rglob('*.npz'):
   if file.name.startswith('inner') or '.tmp.' in file.name:continue
   import re
   tag,mode,c,seed,m=re.fullmatch(r'(.+)_(oct|all)_([a-z]+)_(17|29|43)_(.+)',file.stem).groups()
   with np.load(file) as f:
    i=f['ids'];z=f['z'];s=[17,29,43].index(int(seed))
    assert np.array_equal(i,np.where(b.groups==c)[0]) and np.isfinite(z).all()
    key=(tag,mode,m)
    a=pred.setdefault(key,np.full((3,984),np.nan))
    assert np.isnan(a[s,i]).all()
    a[s,i]=z
    if tag=='projectedA' and mode=='all' and m=='fullvar':
     pred.setdefault((tag,mode,'prior'),np.full((3,984),np.nan))[s,i]=f['off']
    manifest.append(dict(tag=tag,mode=mode,method=m,center=c,seed=seed,n=len(i),version=str(f['version'])))
    cost.append(dict(tag=tag,mode=mode,method=m,train_s=float(f['train']),infer_s=float(f['infer']),peak_mib=float(f['mem']),params=float(f['params']),gradient=float(f['grad'])))
 keys=['tag','mode','method']
 pd.DataFrame(manifest).to_csv(out/'training_manifest.csv',index=False)
 for (tag,mode,m),z in pred.items():
  assert np.isfinite(z).all()
  for c in b.centers:
   i=b.groups==c
   for seed,v in zip([17,29,43],z):
    records.append(dict(tag=tag,mode=mode,method=m,center=c,seed=seed,**scalar(Y[i],v[i])))
 df=pd.DataFrame(records)
 h=df.groupby(keys).mean(numeric_only=True).drop(columns='seed')
 centers=df.groupby(keys+['center']).mean(numeric_only=True).drop(columns='seed')
 seeds=df.groupby(keys+['seed']).mean(numeric_only=True)
 h['worst_auc']=centers.auc.groupby(level=keys).min()
 h['seed_sd']=seeds.auc.groupby(level=keys).std()
 h['center_sd']=centers.auc.groupby(level=keys).std()
 centers.to_csv(out/'center_results.csv');seeds.to_csv(out/'seed_results.csv')
 pd.DataFrame(cost).groupby(keys).mean().to_csv(out/'computational_cost.csv')
 p={m:v for (t,mode,m),v in pred.items() if t=='projectedA' and mode=='all'}
 draws={m:boot(v) for m,v in p.items()}
 for m,v in draws.items():h.loc[('projectedA','all',m),['low','high']]=np.quantile(v,[.025,.975])
 h.to_csv(out/'backbone_comparison.csv')
 a=h.loc['projectedA'].copy()
 a.to_csv(out/'summary.csv');a[['brier','nll','ece']].to_csv(out/'calibration.csv')
 a.loc['all'].to_csv(out/'ablation.csv')
 f='fullvar';s='si_fullvar';k='kl_spatial';j='kl_spatial_si';r='ABMIL'
 pairs=[(f,m) for m in [r,'uniform_reg','global_matched','random_fullvar','entropy']]+[(s,f),(k,f),(k,'kl_identity'),(k,'kl_shuffled')]+[(j,m) for m in [f,s,k,'exact','uniform_reg']]+[(s,r),(k,r)]
 ext='ACMIL RRTMIL DGRMIL ASMIL_ema CLAM DSMIL DTFD TransMIL'.split()
 scores=a.loc['all'].auc
 rows=[]
 for x,y in pairs:
  rows.append(dict(method=x,ref=y,delta=scores[x]-scores[y],**interval(draws[x]-draws[y])))
 def interaction(z):return z[j]-z[k]-z[s]+z[r]
 rows.append(dict(method='interaction',ref='zero',delta=interaction(scores),**interval(interaction(draws))))
 core=adjust(pd.DataFrame(rows));core['family']='primary'
 core[core.method.isin([s,k,j,'interaction'])].to_csv(out/'factorial_interaction.csv',index=False)
 extrows=[dict(method=x,ref=y,delta=scores[x]-scores[y],**interval(draws[x]-draws[y])) for x in [f,j,k,s] for y in ext if y in draws]
 tables=[core]
 if extrows:
  extra=adjust(pd.DataFrame(extrows));extra['family']='external';tables.append(extra)
 pd.concat(tables).to_csv(out/'paired_bootstrap.csv',index=False)
 a.loc['all'].reindex([x for x in ext+[r,f,j,s,k] if x in p]).to_csv(out/'sota_comparison.csv')
 a.loc['all'].reindex([f,'global','global_matched','random_fullvar','fixed','fixed2','fixed3']).to_csv(out/'random_group_control.csv')
 cross=[]
 for (tag,mode,m),z in pred.items():
  ref=(tag,mode,f)
  if ref not in pred:continue
  e=(z>=0)!=Y;u=(pred[ref]>=0)!=Y
  cross.append(dict(tag=tag,mode=mode,method=m,delta_auc=h.loc[(tag,mode,m),'auc']-h.loc[ref,'auc'],error_jaccard=(e&u).sum()/(e|u).sum()))
 pd.DataFrame(cross).to_csv(out/'backbone_effects.csv',index=False)
 print('validated',len(manifest))
if __name__=='__main__':run()
