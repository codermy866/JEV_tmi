from decision_train import *
import decision_train as trn
def run(device):
 for tag in ['towerA','mirageB','visionfmB','jev','bare','dinov2B','convnext_tinyA','resnet50A','vit_b_16A'][device::2]:
  p=b.BASE/'frame_hidden.npy' if tag=='jev' else Path('private/'+tag+'.npy')
  h=hashlib.sha256()
  with p.open('rb') as f:
   for block in iter(lambda:f.read(2**22),b''):h.update(block)
  trn.signature=Path(trn.__file__).read_bytes()+Path(__file__).read_bytes()+h.digest()+b.y.tobytes()+Path('private/logs/hash').read_bytes()
  X=t.tensor(np.load(p),device='cuda',dtype=t.float32)
  for c in b.centers:
   tr,te,x,_,off,*_=b.split(X,c,'outer')
   for m in [19,11,12,15,7,6]:
    for mode in ['oct','all']:
     for seed in seeds:
      fit(x,tr,te,off if mode=='all' else t.zeros_like(off),tag,c,mode,seed,m,f'X{m:02d}')
   del x
  del X
if __name__=='__main__':run(int(sys.argv[1]))
