from .stats import *
import json
def check():
 t=pd.read_csv(out/'training_manifest.csv')
 assert t.job.is_unique and t.version.is_unique and len(t)==1730
 assert (t.grad<1e5).all() and np.isfinite(t[['grad','init','peak','seconds']]).all().all()
 s=pd.read_csv(out/'summary.csv');detail=pd.read_csv(out/'detail.csv');p=pd.read_csv(out/'budget_curve.csv')
 keys=['tag','mode','m']
 assert len(detail)==len(s)*15 and not detail.duplicated(keys+['seed','center']).any()
 assert (detail.groupby(keys+['seed']).n.sum()==984).all() and (detail.groupby(keys+['seed']).pos.sum()==303).all()
 assert np.isfinite(detail[['auc','ap','nll','K','ca5','stable']]).all().all()
 h=s.set_index(keys).sort_index()
 np.testing.assert_allclose(h.K,11-p.groupby(keys).ca.sum())
 assert not (p.groupby(keys).ca.diff() < -1e-9).any()
 assert not (p.ca+p.stable>1+1e-10).any()
 assert not detail.boundary.sum()
 sel=[]
 for c in b.centers:
  r=json.loads((cache/f'lock_{c}.json').read_text())
  sel.append(dict(center=c,**r))
  for seed in seeds:
   for mode in ['all','oct']:
    f=lambda m:dict(np.load(cache/f'projectedA_{mode}_{c}_{seed}_{m}.npz'))
    z=f(40);i=z['ids']
    assert np.array_equal(i,np.where(b.groups==c)[0])
    np.testing.assert_allclose(z['z'],f(r['selected'])['z'],atol=2e-5)
    v=refold[mode][seeds.index(seed),i]
    np.testing.assert_allclose(f(6)['z'],v,atol=6e-5,rtol=1e-5)
 pd.DataFrame(sel).to_csv(out/'locks.csv',index=False)
 a=t[t.job.str.startswith('projectedA_all')].copy()
 a['m']=a.job.str.split('_').str[-1].astype(int)
 a.groupby('m')[['seconds','peak','init','grad']].mean().to_csv(out/'training_cost.csv')
 oldtab=pd.read_csv('results/sampling_final/sota_comparison.csv')
 oldtab=oldtab[oldtab.method.isin(['DSMIL','ACMIL','ASMIL_ema'])].copy()
 oldtab['source']='historical adaptation'
 metrics=['auc','ap','brier','nll','sensitivity','specificity']
 def row(m,name):return dict(method=name,source='historical scalar adaptation',**h.loc[main,'all',m][metrics].to_dict())
 co=pd.read_csv(out/'coco_adaptation.csv')
 assert len(co)==15
 new=pd.DataFrame([row(31,'AEM'),row(32,'Smooth'),dict(method='CoCoMIL',source='new CAP SOE adaptation',**co[metrics].mean().to_dict())])
 pd.concat([oldtab,new])[['method','source']+metrics].to_csv(out/'direct_competitors.csv',index=False)
 print('Verified',len(t),len(detail),len(p))
if __name__=='__main__':
 refold={mode:fetch(6,mode=mode,random=mode=='all')['z'] for mode in ['all','oct']}
 check()
