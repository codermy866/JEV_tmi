from observation_sufficiency.data import *
import json,itertools,hashlib
D=Path('results/jacobian_subspace_final')
P=Path('private/j')
tags=['projectedA','jev','visionfmB','dinov2B']
hist={'Clinical':0,'OCT':1,'R0':2,'Uniform':3,'R10':4,'Weighted':5,'R4':6,'FV05':7,'Half':8,'Batch':9,'Difference':10,'R3':11,'Entropy':31,'Smooth':32,'R9':34,'R11':39,'R1':'M02','R2':'M04','R6':'fixed'}
core=['R0','R10','R4']
one=['R4','R3m','R5m','R8m','R9m','R6m']
two=['b25','b50','R7m']
def split(g):
 b=g.mean(-1,keepdim=True).expand_as(g)
 return g-b,b
def parts(a,v):
 w=a.flatten(1).softmax(1).view_as(a);z=(w*v).sum((1,2))
 return w,z,w*(v-z[:,None,None])
def basis():
 x=t.randn(120,11,dtype=t.double,generator=t.Generator().manual_seed(721))
 return t.linalg.qr(x-x.mean(0)).Q
def load(m,s,tag='projectedA'):
 f=P/f'{tag}_{m}_{s}.npz'
 if f.exists():
  with np.load(f) as a:return tuple(a[k] for k in ['w','v','o'])
 result=[np.empty((984,12,10)),np.empty((984,12,10)),np.empty(984)]
 for c in b.centers:
  with np.load(P/f'fit_{c}_{s}_{m}.npz') as a:
   assert np.array_equal(a['ids'],np.where(b.groups==c)[0])
   for x,k in zip(result,['w','v','o']):x[a['ids']]=a[k]
 return result
def audit():
 from sklearn.metrics import roc_auc_score
 ref=pd.read_csv(out/'summary.csv')
 tab=pd.read_csv('results/decision_sensitivity/training_manifest.csv')
 rows=[]
 for tag in tags:
  for m in (hist if tag==tags[0] else core):
   k=hist[m];src='47b569c' if tag==tags[0] else '3d30136'
   if k in [8,39]:src='ece118a'
   for s in seeds:
    prev=P/f'{tag}_{m}_{s}.npz'
    if prev.exists():
     w,v,o=load(m,s,tag);z=o+(w*v).sum((1,2));auc=np.mean([roc_auc_score(b.y[b.groups==c],z[b.groups==c]) for c in b.centers]);rows.append(dict(tag=tag,m=m,seed=s,source='8c4b577' if k in ['M02','M04'] else src,auc=auc,folds=5,checkpoint='predictions only',prediction='verified',protocol='LOCO AdamW 20/64 lr .00012 wd .02',scope='single modality' if m in ['Clinical','OCT'] else 'fixed'));continue
    if k in ['M02','M04','fixed']:
     w,v,o=np.empty((984,12,10)),np.empty((984,12,10)),np.empty(984)
     for c in b.centers:
      name=f'projectedA_all_{c}_{s}_{k}.npz'
      if k=='fixed':
       f,=[p for r in [old/'mil',*old.glob('sf_extra*')] for p in r.rglob(name)];ver=versions[tag,'all',c,s,k]
      else:
       src='8c4b577';f=Path('private/ds')/name
       ver=tab.query('tag=="projectedA" and mode=="all" and outer==@c and seed==@s and method==@k').version.item()
      with np.load(f) as a:
       i=a['ids'];assert np.array_equal(i,np.where(b.groups==c)[0]) and str(a['version'])==ver
       w[i]=softmax(a['a'].astype(float).reshape(len(i),120),1).reshape(-1,12,10);v[i]=a['v'];o[i]=a['off']
       np.testing.assert_allclose(o[i]+(w[i]*v[i]).sum((1,2)),a['z'],atol=1e-5)
    else:w,v,o,_=read(k,s,tag)
    z=o+(w*v).sum((1,2));assert np.isfinite(z).all()
    np.savez(P/f'{tag}_{m}_{s}.npz',w=w,v=v,o=o)
    auc=np.mean([roc_auc_score(b.y[b.groups==c],z[b.groups==c]) for c in b.centers])
    rows.append(dict(tag=tag,m=m,seed=s,source=src,auc=auc,folds=5,checkpoint='not needed' if m!='R4' else 'replay for probe on projectedA',prediction='verified',protocol='LOCO AdamW 20/64 lr .00012 wd .02',scope='single modality' if m in ['Clinical','OCT'] else 'fixed'))
   if isinstance(k,int):
    r=ref.query('tag==@tag and mode=="all" and m==@k')
    assert abs(np.mean([x['auc'] for x in rows[-3:]])-r.auc.item())<1e-5,(tag,m)
   print(tag,m,flush=True)
 pd.DataFrame(rows).to_csv(D/'reuse.csv',index=False)
if __name__=='__main__':audit()
