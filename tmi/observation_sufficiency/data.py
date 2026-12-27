from decision_data import b,old,versions,Path,np,pd,softmax,expit,t
out=Path('results/observation_sufficiency')
cache=Path('private/osl')
seeds=[17,29,43]
history=dict(enumerate(['prior','ABMIL','ABMIL','uniform','uniform_reg','weighted','fullvar','fv5','half','random_fullvar','stable','global']))
history.update({31:'entropy',32:'smooth',33:'si_fullvar',34:'l2',35:'temp',39:'zero'})
def read(m,seed,tag='projectedA',mode='all',return_logits=False):
 a,v=np.empty((2,984,12,10));o,z=np.empty((2,984));sd=np.ones(984)
 if m==1:mode='oct'
 for c in b.centers:
  if tag=='projectedA' and m in history:
   name=history[m] if m else 'fullvar'
   prefix=f'{tag}_{mode}_{c}_{seed}_'
   if name in ('half','zero'):
    f=Path('private/center')/(prefix+'V-'+name+'.npz')
    tab=pd.read_csv('results/centering/manifest.csv')
    ver=tab[(tab.family=='V')&(tab.arm==name)&(tab['mode']==mode)&(tab.center==c)&(tab.seed==seed)].version.item()
   else:
    f,=[p for d in [old/'mil',*old.glob('sf_extra*')] for p in d.rglob(prefix+name+'.npz')]
    ver=versions[tag,mode,c,seed,name]
  else:
   f=cache/f'{tag}_{mode}_{c}_{seed}_{m}.npz';ver=None
  with np.load(f) as d:
   if ver is not None:assert ver==str(d['version'])
   i=d['ids']; assert np.array_equal(i,np.where(b.groups==c)[0])
   for p,key in zip([a,v,o,z],['a','v','off','z']):p[i]=d[key]
   if 'sd' in d:sd[i]=d['sd']
 if m in [3,4]:a.fill(0)
 if m==35:a/=2
 w=softmax(a.reshape(984,120),1).reshape(a.shape)
 np.testing.assert_allclose((v*w).sum((1,2))+o,z,atol=5e-5,rtol=1e-5)
 if m==0:v.fill(0);a.fill(0);w.fill(1/120)
 if return_logits:return a,w,v,o,sd
 return w,v,o,sd
