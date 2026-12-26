from decision_data import *
from sampling_stats import boot,interval,adjust,W,Y
from native_stats import scalar
import re
from functools import lru_cache
hist={0:'ABMIL',1:'entropy',6:'fullvar',7:'smooth',11:'stable',12:'global',13:'global_matched',14:'fixed',15:'random_fullvar',16:'uniform_reg',17:'l2',19:'weighted',20:'exact'}
@lru_cache(None)
def pred(m,mode='all',tag='projectedA'):
 arr=np.empty((3,984))
 for j,s in enumerate([17,29,43]):
  for c in b.centers:
   if m.startswith('M') and int(m[1:]) in hist or m.startswith('pub'):
    name=hist[int(m[1:])] if m.startswith('M') else m[3:]
    p,=[f for d in [old/'mil',*old.glob('sf_*')] for f in d.rglob(f'{tag}_{mode}_{c}_{s}_{name}.npz')]
   else:p=Path('private/ds')/f'{tag}_{mode}_{c}_{s}_{m}.npz'
   with np.load(p) as d:
    i=d['ids']
    if old in p.parents:assert str(d['version'])==versions[tag,mode,c,s,name]
    assert np.array_equal(i,np.flatnonzero(b.groups==c))
    arr[j,i]=d['z']
 assert np.isfinite(arr).all()
 return arr
def audit():
 rows=[]
 for p in Path('private/ds').glob('*.npz'):
  tag,mode,c,s,m=re.fullmatch(r'(.+)_(oct|all)_([a-z]+)_(17|29|43)_(.+)',p.stem).groups()
  held=c
  if tag in ('inner','confirm'):held=b.centers[(list(b.centers).index(c)+1)%5]
  if tag.startswith('teacher'):held=next(h for h in b.centers if tag.endswith(h))
  with np.load(p) as d:
   assert np.array_equal(d['ids'],np.flatnonzero(b.groups==held)) and np.isfinite(d['z']).all()
   rows.append(dict(tag=tag,mode=mode,outer=c,held=held,seed=int(s),method=m,version=str(d['version']),n=len(d['z']),train=float(d['train']),infer=float(d['infer']),mem=float(d['mem']),coef=float(d['coef']),ratio0=d['stats'][3],ratio1=d['stats'][7],sd=float(d['sd'])))
 a=pd.DataFrame(rows);print(a.groupby('tag').size(),flush=True)
 a.to_csv(out/'training_manifest.csv',index=False)
 a.groupby(['tag','mode','method'])[['train','infer','mem','coef','ratio0','ratio1','sd']].mean().to_csv(out/'computational_cost.csv')
def run():
 audit()
 h={};draws={};centers=[]
 def measure(m,mode):
  z=pred(m,mode)
  parts=[]
  for c in b.centers:
   i=b.groups==c
   row=pd.DataFrame([scalar(Y[i],v[i]) for v in z]).mean()
   parts.append(row);centers.append(dict(method=m,mode=mode,center=c,**row))
  g=pd.DataFrame(parts)
  a=dict(method=m,mode=mode,**g.mean(),worst_auc=g.auc.min(),center_sd=g.auc.std())
  if mode=='all':
   draws[m]=boot(z);a.update(low=np.quantile(draws[m],.025),high=np.quantile(draws[m],.975))
  return a
 ms=[f'M{i:02}' for i in range(21) if i!=18]+[f'B{i:02}' for i in range(1,21) if i!=18]+['D03','D04','D05','D06','D08','D09','D10']+['pub'+m for m in 'DSMIL ACMIL ASMIL_ema RRTMIL DGRMIL CLAM TransMIL'.split()]
 table=pd.DataFrame([measure(m,mode) for mode in ['all','oct'] for m in ms])
 table.to_csv(out/'summary.csv',index=False)
 pd.DataFrame(centers).to_csv(out/'center_results.csv',index=False)
 table[['method','mode','brier','ece','nll']].to_csv(out/'calibration.csv',index=False)
 for prefix,file in [('M','constraint_object_comparison'),('B','gradient_matched_comparison'),('D','ablation'),('pub','sota_comparison')]:
  table[table.method.str.startswith(prefix)].to_csv(out/(file+'.csv'),index=False)
 scores=table[table['mode']=='all'].set_index('method').auc
 primary=[('M11','M07'),('M06','M16'),('M06','M13'),('M06','M15'),None,('D10','M06'),('M06','M19'),('M06','pubDSMIL')]
 tests=[]
 for family,pairs in [('primary',primary)]+[(q,[(q+str(i).zfill(2),q+str(j).zfill(2)) for i,js in [(11,[7,8,9,10]),(6,[2,3,4,5,13,14,15,16,17])] for j in js]) for q in 'MB']:
  rows=[]
  for n,pair in enumerate(pairs,1):
   if not pair:rows.append(dict(test=n,method='not_run',ref='M06',p=1));continue
   m,r=pair
   rows.append(dict(test=n,method=m,ref=r,delta=scores[m]-scores[r],**interval(draws[m]-draws[r])))
  a=adjust(pd.DataFrame(rows));a['family']=family;tests.append(a)
 pd.concat(tests).to_csv(out/'paired_bootstrap.csv',index=False)
 prev=pd.read_csv('results/sampling_final/backbone_comparison.csv')
 prev=prev[prev.method.isin(['fullvar','ABMIL','uniform_reg','global_matched','entropy'])].copy()
 extra=[]
 for tag in prev.tag.unique():
  if tag=='projectedA':continue
  for mode in ['oct','all']:
   for m in ['X19','X11','X12','X15','X07','X06']:
    v=pred(m,mode,tag)
    a=pd.DataFrame([scalar(Y[b.groups==c],u[b.groups==c]) for c in b.centers for u in v]).mean()
    extra.append(dict(tag=tag,mode=mode,method=m,**a))
 add=table[table.method.isin(['M19','M11','M12','M15','M07','M06'])].copy()
 add['tag']='projectedA';add.method=add.method.str.replace('M','X')
 cross=pd.concat([prev,add,pd.DataFrame(extra)])
 ref=cross[cross.method=='fullvar'].set_index(['tag','mode']).auc
 cross['delta']=cross.auc-[ref[t,m] for t,m in zip(cross.tag,cross['mode'])]
 cross.to_csv(out/'backbone_comparison.csv',index=False)
if __name__=='__main__':run()
