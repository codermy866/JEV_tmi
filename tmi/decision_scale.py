from decision_train import *
import decision_train as trn
def run():
 trn.signature=Path(trn.__file__).read_bytes()+Path(__file__).read_bytes()+b.y.tobytes()+Path('private/logs/hash').read_bytes()
 X=t.tensor(np.load('private/projectedA.npy'),device='cuda')
 for c in b.centers:
  tr,te,x,_,off,*_=b.split(X,c,'outer')
  for m in [6,19,11,13,15,16,1,7,12,14,17,20]:
   for mode in ['all','oct']:
    for seed in seeds:
     fit(x,tr,te,off if mode=='all' else t.zeros_like(off),'scale',c,mode,seed,m,f'M{m:02d}')
  del x
if __name__=='__main__':run()
