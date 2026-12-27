import decision_train as dt
from decision_train import *
arms=['zero','half','exact','over','stop','mean']
def target(m,a,v,z,w,x,aux,gen):
 fam,arm=m.split('-')
 center={'zero':0*z,'half':z*.5,'exact':z,'over':1.5*z,'stop':z.detach(),'mean':v.mean((1,2))}[arm]
 q=w*120*(v-center[:,None,None])
 return q.var(-1,unbiased=False).mean() if fam=='V' else q.diff(dim=-1).square().mean()
def run(fam):
 dt.risk=target
 dt.signature=Path(__file__).read_bytes()+Path(dt.__file__).read_bytes()+Path('private/logs/hash').read_bytes()+b.y.tobytes()+b'8c4b577'
 X=t.tensor(np.load('private/projectedA.npy'),device='cuda')
 assert X.shape==(984,12,10,5120) and b.y.sum()==303
 for c in b.centers:
  tr,te,x,_,off,*_=b.split(X,c,'outer')
  for arm in arms:
   m=fam+'-'+arm
   for mode in ['all','oct']:
    for seed in seeds:fit(x,tr,te,off if mode=='all' else t.zeros_like(off),'projectedA',c,mode,seed,m,m)
  del x
if __name__=='__main__':run(sys.argv[1])
