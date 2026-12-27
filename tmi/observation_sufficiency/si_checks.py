from .conditional_stats import *
from scipy.stats import beta
def thresholds():
 rows=[];checks=[]
 for c in b.centers:
  for s in seeds:
   held=[h for h in b.centers if h!=c]
   bases=[old_inner(c,h,s) for h in held]
   target=np.concatenate([v['z'][Y[v['ids']]==1] for v in bases])
   cut=np.quantile(target,.2,method='lower')
   for m in [0,2,3,5,6,7,9,10,13,14,20,21,23,24,26,27,28,50,51]:
    w,v,o=assemble(m,s,'projectedA','all');i=b.groups==c
    z=o[i]+(w[i]*v[i]).sum((1,2));y=Y[i]
    u=(v[i]+o[i,None,None]-cut)
    ww=t.tensor(w[i]);a=t.tensor(u)
    ca=certify(ww,a*t.tensor(2*y-1)[:,None,None])[0][:,4]
    fn=certify(ww,-a)[0][:,4]
    rows.append(dict(center=c,seed=s,m=m,cut=cut,sensitivity=(z[y==1]>=cut).mean(),specificity=(z[y==0]<cut).mean(),ca5=ca.double().mean().item(),stableFN=fn[y==1].double().mean().item()))
   for m in [23,27]:
    for h,v in zip(held,bases):
     p=root/f'in_{c}_{h}_{s}_{m}.npz'
     if p.exists():
      a=score(dict(np.load(p)));r=score(v)
      checks.append(dict(center=c,held=h,seed=s,m=m,full=a['nll']-r['nll']-.005,octloss=a['octloss']-r['octloss']-.005))
 pd.DataFrame(rows).to_csv(dest/'thresholds.csv',index=False)
 pd.DataFrame(checks).to_csv(dest/'constraint_generalization.csv',index=False)
def verify():
 a=pd.read_csv(dest/'training_manifest.csv');assert len(a)==len(list((Path('private/ck')).glob('*.pt')))-15
 assert (a.grad<1e5).all()
 assert np.isfinite(a[['grad','seconds','peak','start','end']]).all().all()
 for job in a.job:
  path=root/(job+'.npz')
  with np.load(path) as f:
   assert np.isfinite(f['trace']).all()
   assert len(set(f['ids']))==len(f['ids'])
   np.testing.assert_allclose((f['w']*f['v']).sum((1,2))+f['off'],f['z'],atol=1e-5)
   if job.startswith('in_'):
    _,c,h,*_=job.split('_')
    assert np.all(b.groups[f['ids']]==h) and c!=h
   elif not job.startswith('teacher'):
    assert np.all(b.groups[f['ids']]==job.split('_')[2])
 d=pd.read_csv(dest/'summary.csv')
 h=d[(d.tag=='projectedA')&(d['mode']=='all')].set_index('m')
 hist0=pd.read_csv(dest/'historical.csv').set_index('m')
 for k in ['auc','nll','harm','correction','damage','stableFN']:
  np.testing.assert_allclose(h.loc[hist0.index,k],hist0[k])
 assert (h.harm-h.benefit-h.net).abs().max()<1e-10
 print('verified',len(a),len(d))
def mech():
 stats={};rows=[]
 b0=get(5)
 for m in [5,13,14,20,21,22,23,24,25,26,27,28,29,30,33,34,38,39,50]:
  a=get(m);stats[m]=draws(a,b0,False)
 for m,controls0 in [(21,[5,28]),(28,[5,29,30,33,34]),(24,[5,25]),(26,[5,13]),(27,[5,23]),(20,[22,38,39]),(50,[21,26,28])]:
  for r in controls0:
   for k in ['harm','auc']:
    x=stats[m][k]-stats[r][k]
    rows.append(dict(m=m,ref=r,metric=k,bootstrap_mean=x.mean(),**interval(x)))
 adjust(pd.DataFrame(rows)).to_csv(dest/'mechanism_tests.csv',index=False)
if __name__=='__main__':
 if sys.argv[1]=='thresholds':thresholds()
 else:verify();mech()
