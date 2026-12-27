from .si_post import *
from .correction_analysis import analyze
from .stats import W,boot,interval,adjust,apdraw
from scipy.optimize import minimize_scalar
def draws(d,base,full):
 z=d['z'];wrong=(base['off']>=0)!=Y;ok=(z>=0)==Y
 vals=dict(harm=d['harm'][:,:,4])
 res=dict(auc=boot(z))
 if full:
  vals.update(nll=np.logaddexp(0,z*(1-2*Y)),coc=d['coc'][:,:,4],stableFN=~ok&d['co'][:,:,4],correction=ok,damage=~ok,brier=(expit(z)-Y)**2)
  res['ap']=apdraw(z)
 for k,v in vals.items():
  controls={'stableFN':np.broadcast_to(Y,z.shape),'correction':wrong,'damage':~wrong}
  mask=controls.get(k,np.ones_like(z))
  assert np.array_equal(mask[0],mask[1]) and np.array_equal(mask[1],mask[2])
  r=0
  for c,w in W.items():
   i=b.groups==c;n=w@mask[0,i];assert n.min()>0
   r=r+(w@(v*mask).mean(0)[i])/n/5
  res[k]=r
 return res
def paired(h,tags):
 ci=[];rows=[]
 for tag in tags:
  main=tag=='projectedA'
  ms=[5,6,7,3,10,48,45,50,51,11] if main else [5,50]
  base=get(5,tag);stats={}
  for m in ms:
   d=get(m,tag);stats[m]=draws(d,base,main)
   for k,a in stats[m].items():
    ci.append(dict(tag=tag,m=m,metric=k,estimate=h.loc[(tag,'all',m),k],low=np.quantile(a,.025),high=np.quantile(a,.975)))
   print('bootstrap',tag,m,flush=True)
  for m in ([50,51] if main else [50]):
   for r in ([5,6,7,3,10,48,45,11] if main else [5]):
    for k in stats[m]:
     family='cross' if not main else 'additional' if r==11 else 'primary' if k in ['auc','harm'] else 'guard' if k in ['nll','stableFN','correction','coc'] else 'secondary'
     diff=h.loc[(tag,'all',m),k]-h.loc[(tag,'all',r),k]
     v=interval(stats[m][k]-stats[r][k])
     rows.append(dict(family=family,tag=tag,m=m,ref=r,metric=k,delta=diff,**v,**({f'NI{x}':v['low']>-x for x in [.005,.01,.02]} if k=='auc' else {})))
 pd.DataFrame(ci).to_csv(dest/'confidence_intervals.csv',index=False)
 pd.concat([adjust(a) for _,a in pd.DataFrame(rows).groupby('family')]).to_csv(dest/'paired_bootstrap.csv',index=False)
def controls():
 rows=[]
 for s in seeds:
  for c in b.centers:
   i=b.groups==c;refsd=float(np.load(cache/f'projectedA_all_{c}_{s}_6.npz')['sd'])
   for m in list(dict.fromkeys([5,6,7,50,51,locked(c)['research']])):
    k=locked(c)['research' if m==50 else 'deployment'] if m in [50,51] else m
    a=get(m);j=seeds.index(s);o=a['off'][j,i];r=a['oct'][j,i];y=Y[i]
    inner=[old_inner(c,h,s) if k==5 else dict(np.load(root/f'in_{c}_{h}_{s}_{k}.npz')) for h in b.centers if h!=c]
    def nll(tau):return np.mean([np.logaddexp(0,(1-2*Y[v['ids']])*v['z']*tau).mean() for v in inner])
    temp=minimize_scalar(nll,bounds=(.05,10),method='bounded').x
    v=np.random.default_rng(s).permutation(len(r))
    cases=dict(clean=o+r,prior=o,shuffle_oct=o+r[v],shuffle_base=o[v]+r,temperature=temp*(o+r))
    if k==7:
     sd=pd.read_csv('results/centering/manifest.csv').query('family=="V" and arm=="half" and mode=="all" and seed==@s and center==@c').source_sd.item()
     cases['matched']=o+r*refsd/sd
    elif k!=6:
     sd=refsd if k==5 else float(np.load(root/f'projectedA_all_{c}_{s}_{k}.npz')['sd'])
     cases['matched']=o+r*refsd/sd
    for kind,z in cases.items():rows.append(dict(center=c,seed=s,m=m,kind=kind,temp_inverse=temp,**scalar(y,z)))
 pd.DataFrame(rows).to_csv(dest/'controls.csv',index=False)
def complexity(t0):
 a=t0[t0.job.str.contains('_all_|_oct_')&~t0.job.str.startswith('teacher')].copy()
 a[['tag','mode']]=a.job.str.split('_',expand=True)[[0,1]]
 a.groupby(['tag','mode','method'])[['seconds','params','peak','grad']].mean().to_csv(dest/'complexity.csv')
def main():
 tags=['projectedA']+(others if gate() else [])
 a=[analyze(all_models),analyze(oct_models,mode='oct')]
 for tag in tags[1:]:a.append(analyze(cross_models,tag=tag))
 d=pd.concat(a);keys=['tag','mode','m'];assert not d.duplicated(keys+['seed','center']).any()
 assert (d.groupby(keys+['seed']).n.sum()==984).all()
 assert np.isfinite(d[['auc','harm','correction','damage','nll','stableFN']]).all().all()
 d.to_csv(dest/'detail.csv',index=False)
 c=d.groupby(keys+['center']).mean(numeric_only=True).drop(columns='seed')
 h=c.groupby(level=keys).mean().drop(columns=['n','A','B','C','D'])
 h['worst_auc']=c.auc.groupby(level=keys).min();h['worst_nll']=c.nll.groupby(level=keys).max()
 h['sd_seed']=d.groupby(keys+['seed']).auc.mean().groupby(level=keys).std()
 h.to_csv(dest/'summary.csv');c.to_csv(dest/'centers.csv')
 d[keys+['seed','center','n','A','B','C','D','correction','damage','net_correction']].to_csv(dest/'correction_damage.csv',index=False)
 for name,k in [('stable_error','stable'),('stable_false_negative','stableFN')]:d[keys+['seed','center',k]].to_csv(dest/(name+'.csv'),index=False)
 h.xs(('projectedA','all'),level=('tag','mode')).to_csv(dest/'ablation.csv')
 h.reset_index().query('mode=="all" and m in @cross_models').to_csv(dest/'backbone_comparison.csv',index=False)
 t0=pd.read_csv(dest/'training_manifest.csv')
 assert t0.version.is_unique and t0.job.is_unique
 complexity(t0)
 pd.DataFrame([dict(outer=c,**locked(c)) for c in b.centers]).to_csv(dest/'locks.csv',index=False)
 paired(h,tags);controls()
if __name__=='__main__':main()
