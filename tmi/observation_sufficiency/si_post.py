from .run_conditional_study import *
from .conditional_eval import run as evaluate_one
all_models=sorted([*hist,*models,50,51])
oct_models=[2,3,4,5,6,7,8,9,10,11,12,*range(13,31),48,50,51]
others=['towerA','mirageB','dinov2B','jev','visionfmB']
cross_models=[2,3,5,6,11,13,21,28,50]
def assemble(m,s,tag,mode):
 w,v=np.empty((2,984,12,10));o=np.empty(984)
 for c in b.centers:
  q=locked(c)['research' if m==50 else 'deployment'] if m in [50,51] else 5 if m==35 else m
  i=np.flatnonzero(b.groups==c)
  if q in hist:
   W,V,O,_=read(hist[q],s,tag,mode);w[i]=W[i];v[i]=V[i];o[i]=O[i]
  else:
   with np.load(root/f'{tag}_{mode}_{c}_{s}_{q}.npz') as a:
    assert np.array_equal(a['ids'],i);w[i]=a['w'];v[i]=a['v'];o[i]=a['off']
 return w,v,o
def post(tag,mode,ms):
 for m in ms:
  for s in seeds:
   if m not in [50,51,35]:evaluate_one(m,s,tag,mode);continue
   p=root/f'eval_{tag}_{mode}_{s}_{m}.npz'
   if p.exists():continue
   a=assemble(m,s,tag,mode)
   res=metrics(*[t.tensor(x,device='cuda',dtype=t.double) for x in [*a,2*Y-1]],list(range(1,11)),512 if tag=='projectedA' else 128)
   tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**res);tmp.replace(p)
if __name__=='__main__':
 i=int(sys.argv[1])
 if sys.argv[2]=='main':
  post('projectedA','all',all_models[i::2]);post('projectedA','oct',oct_models[i::2])
 elif gate():
  for tag in (others[:3] if not i else others[3:]):post(tag,'all',cross_models)
