from decision_data import *
from torch.nn import functional as F
from native_stats import scalar
import hashlib,os,time,sys
from jev_interval import penalty
import site_budget as sb
cache=Path('private/ds')
seeds=(17,29,43)
levels=(.01,.03,.1,.3,1.,3.)
def risk(m,a,v,z,w,x,aux,gen):
 q=w*120*(v-z[:,None,None])
 u=w*120
 if m==1:return (w*w.clamp_min(1e-15).log()).sum((1,2)).mean()
 if 2<=m<=11:
  h=[a,u,v,u*v,q][(m-2)%5]
  return h.var(-1,unbiased=False).mean() if m<=6 else h.diff(dim=-1).square().mean()
 if m in (12,13):return q.square().mean()*(108/119 if m==13 else 1)
 if m in (14,15):
  perm=aux['perm'] if m==14 else t.randperm(120,generator=gen,device='cuda')
  return q.flatten(1)[:,perm].view_as(q).var(-1,unbiased=False).mean()
 if m==16:return v.var(-1,unbiased=False).mean()
 if m==17:return z.square().mean()
 if m==19:
  f=F.normalize(x,dim=-1)
  edges=(-(1-(f[:,:,1:]*f[:,:,:-1]).sum(-1)).clamp_min(0)/aux['scale']).softmax(-1)
  return 10*penalty(w,v,z,'weighted',edges,None)
 if m==20:return sb.regularizer('exact',a,v,aux['ix'],gen)/.1
 i,j=aux['pairs']
 d=q[:,:,i]-q[:,:,j];sq=d.square()
 if m==103:sq=t.where(d.abs()<1,sq,2*d.abs()-1)
 if m in (104,110):sq=2*sq/(t.sqrt(1+sq)+1)
 weight=1
 if m==105:weight=t.exp(-(j-i).float()/3)
 if m==106:
  f=F.normalize(x,dim=-1);weight=t.exp((f@f.transpose(-1,-2))[:,:,i,j])
 if m in [108,109,110]:
  e=aux['teach']
  if m==108:e=e.flatten(1)[:,aux['perm']].view_as(e)
  weight=1/(1+e[:,:,i]+e[:,:,j])
 if m in [105,106,108,109,110]:weight=weight/weight.mean(-1,keepdim=True)
 return (sq*weight).sum(-1).mean()/100
def gn(l,net):
 return t.stack([g.norm() for g in t.autograd.grad(l,list(net.parameters()),retain_graph=True,allow_unused=True) if g is not None]).norm()
def fit(x,tr,te,off,tag,c,mode,seed,m,name,ratio=None,teacher=None):
 file=cache/f'{tag}_{mode}_{c}_{seed}_{name}.npz'
 version=hashlib.sha256(signature+tr.tobytes()+te.tobytes()+file.name.encode()+str((m,ratio)).encode()+off.cpu().numpy().tobytes()+(b'' if teacher is None else teacher.cpu().numpy().tobytes())).hexdigest()
 if file.exists():
  with np.load(file) as f:
   assert str(f['version'])==version and np.array_equal(f['ids'],te) and np.isfinite(f['z']).all()
   return f['z']
 assert not np.intersect1d(tr,te).size
 print('START',file.name,os.getpid(),flush=True)
 t.manual_seed(seed);rng=np.random.default_rng(seed);gen=t.Generator(device='cuda').manual_seed(seed+612)
 net=b.Net(x.size(-1)).cuda()
 opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
 y=t.tensor(b.y,dtype=t.float32,device='cuda')
 aux=dict(pairs=t.triu_indices(10,10,1,device='cuda'),perm=t.randperm(120,generator=t.Generator().manual_seed(721)).cuda(),ix=sb.indices(5,'cuda'))
 if m==19:
  f=F.normalize(x[tr],dim=-1);aux['scale']=(1-(f[:,:,1:]*f[:,:,:-1]).sum(-1)).clamp_min(0).median().clamp_min(1e-6);del f
 def forward(i):
  a,v=net(x[i]);w=a.flatten(1).softmax(1).view_as(a)
  if m==16:w=t.ones_like(a)/120
  if m==20:w=a.softmax(-1)/12
  return a,v,w,(w*v).sum((1,2))
 log=[];coef=.1;losses=[]
 t.cuda.reset_peak_memory_stats();start=time.time()
 for epoch in range(20):
  ids=rng.permutation(tr)
  for j in range(0,len(ids),64):
   i=ids[j:j+64];a,v,w,z=forward(i)
   if teacher is not None:aux['teach']=teacher[i]
   reg=risk(m,a,v,z,w,x[i],aux,gen)
   ce=F.binary_cross_entropy_with_logits(z+off[i],y[i])
   if (epoch==0 and not j) or (epoch==19 and j+64>=len(ids)):
    nr=gn(reg,net);nc=gn(ce,net)
    if epoch==0 and ratio is not None:coef=float(ratio*nc/nr.clamp_min(1e-12))
    log.extend([float(nc),float(nr),float(reg.detach()),float(coef*nr/nc)])
   loss=ce+coef*reg
   opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(loss.detach())
 assert t.isfinite(t.stack(losses)).all() and np.isfinite(log).all()
 train=time.time()-start
 net.eval()
 with t.no_grad():
  sd=t.cat([forward(i)[3] for i in np.array_split(tr,12)]).std().item()
  start=time.time();a,v,w,r=forward(te);z=(r+off[te]).cpu().numpy();infer=time.time()-start
 assert np.isfinite(z).all()
 tmp=file.with_suffix('.tmp.npz')
 np.savez(tmp,version=version,ids=te,a=a.cpu().numpy(),v=v.cpu().numpy(),off=off[te].cpu().numpy(),z=z,stats=log,sd=sd,coef=coef,train=train,infer=infer,mem=t.cuda.max_memory_allocated()/2**20)
 tmp.replace(file)
 print('DONE',file.name,round(train,2),flush=True)
 return z
def run(device):
 global signature
 signature=Path(__file__).read_bytes()+Path('private/logs/hash').read_bytes()+b.y.tobytes()+b'47b569c'
 X=t.tensor(np.load('private/projectedA.npy'),device='cuda')
 ms=[*range(1,18),19,20][device::2]
 for stage in ['A','B']:
  for idx,c in enumerate(b.centers):
   held=b.centers[(idx+1)%5]
   selection={}
   if stage=='B':
    tr,te,x,_,off,*_=b.split(X,c,held)
    for m in ms:
     for mode in ['all','oct']:
      rec=[]
      for j,ratio in enumerate(levels):
       z=fit(x,tr,te,off if mode=='all' else t.zeros_like(off),'inner',c,mode,17,m,f'B{m:02d}r{j}',ratio)
       r=scalar(b.y[te],z);rec.append((-r['auc'],r['nll'],ratio))
      selection[m,mode]=min(rec)[2]
    del x
   tr,te,x,_,off,*_=b.split(X,c,'outer')
   for m in ms:
    if stage=='A' and m not in [2,3,4,5,8,9,10]:continue
    for mode in ['all','oct']:
     for seed in seeds:
      fit(x,tr,te,off if mode=='all' else t.zeros_like(off),'projectedA',c,mode,seed,m,('M' if stage=='A' else 'B')+f'{m:02d}',selection.get((m,mode)))
   del x
if __name__=='__main__':run(int(sys.argv[1]))
