from .subspace import *
from torch.nn.functional import binary_cross_entropy_with_logits as ce
import time,subprocess
def reg(m,a,v,B,ix):
 w,z,g=parts(a,v);q=120*g
 var=lambda q:q.var(-1,unbiased=False).mean()
 if m=='R4':return var(120*w*(v-z[:,None,None]))
 if m=='R3m':return q.square().mean()
 if m=='R9m':return z.square().mean()
 if m in ['R6m','R7m']:return var(q.flatten(1)[:,ix].view_as(q))
 if m=='R8m':
  x=q.flatten(1);x=x-x.mean(1,keepdim=True)
  return (x-(x@B)@B.T).square().mean()
 between=q.mean(2).square().mean()
 return between if m=='R5m' else var(q)+{'b25':.25,'b50':.5}[m]*between
def norm(l,net):
 return t.stack([g.norm() for g in t.autograd.grad(l,list(net.parameters()),allow_unused=True,retain_graph=True) if g is not None]).norm()
def perm(k):return t.randperm(120,generator=t.Generator().manual_seed(721+k)).cuda()
def calibrate(x,tr,o,s,B,y):
 t.manual_seed(s);net=b.Net(x.size(-1)).cuda()
 batches=np.random.default_rng(s).permutation(tr)[:192].reshape(3,64)
 ratios=[]
 for i in batches:
  a,v=net(x[i]);base=norm(ce(parts(a,v)[1]+o[i],y[i]),net)
  ratios.append([float(norm(reg(m,a,v,B,perm(0)),net)/base) for m in one+two])
 h=np.array(ratios).mean(0)
 return dict(zip(one+two,.1*h[0]/h))
def waitmem():
 while True:
  free,_=t.cuda.mem_get_info()
  if free+t.cuda.memory_reserved()-t.cuda.memory_allocated()>2.9*2**30:return
  time.sleep(30)
def run(stage):
 t.set_num_threads(1)
 raw=np.load('private/projectedA.npy',mmap_mode='r')
 h=hashlib.sha256()
 with open('private/projectedA.npy','rb') as stream:h.update(stream.read(raw.offset))
 for x in np.array_split(raw,80):h.update(x.tobytes())
 assert h.hexdigest()==Path('private/logs/hash').read_text().split()[0]
 while t.cuda.mem_get_info()[0]<12*2**30:time.sleep(30)
 X=t.tensor(np.asarray(raw),dtype=t.float32,device='cuda')
 B=basis().float().cuda();y=t.tensor(b.y,dtype=t.float32,device='cuda')
 for c in b.centers:
  tr,te,x,_,o,*_=b.split(X,c,'outer')
  assert np.array_equal(te,np.where(b.groups==c)[0])
  for s in seeds:
   co=calibrate(x,tr,o,s,B,y)
   for m in one if stage==1 else two:
    f=P/f'fit_{c}_{s}_{m}.npz'
    if f.exists():
     with np.load(f) as d:assert np.array_equal(d['ids'],te) and np.isfinite(d['z']).all() and np.isclose(co[m],d['coef'])
     continue
    waitmem();t.manual_seed(s);rng=np.random.default_rng(s)
    net=b.Net(x.size(-1)).cuda();opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
    logs=[];losses=[];start=time.time();t.cuda.reset_peak_memory_stats()
    for e in range(20):
     order=rng.permutation(tr);ix=perm(e if m=='R7m' else 0)
     for j in range(0,len(order),64):
      i=order[j:j+64];a,v=net(x[i]);z=parts(a,v)[1]
      l=ce(z+o[i],y[i]);r=co[m]*reg(m,a,v,B,ix)
      if e in [0,9,19] and j<192:logs.append([e+1,float(norm(l,net)),float(norm(r,net))])
      opt.zero_grad(set_to_none=True);loss=l+r;loss.backward();opt.step();losses.append(loss.detach())
    assert t.stack(losses).isfinite().all()
    net.eval()
    with t.no_grad():
     a,v=net(x[te]);w,z,_=parts(a,v);z=(z+o[te]).cpu().numpy()
     if m=='R4':
      W,V,O=load('R4',s)
      np.testing.assert_allclose(z,(O+(W*V).sum((1,2)))[te],atol=1e-4)
     r=t.cat([parts(*net(x[i]))[1] for i in np.array_split(tr,12)])
     tmp=f.with_suffix('.tmp.npz')
     np.savez(tmp,ids=te,w=w.cpu().numpy(),v=v.cpu().numpy(),o=o[te].cpu().numpy(),z=z,sd=r.std().item(),logs=logs,coef=co[m],start=start,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated()/2**20)
     t.save(net.state_dict(),f.with_suffix('.pt'));tmp.replace(f)
     print(f.stem,co[m],time.time()-start,flush=True)
  del x
if __name__=='__main__':
 import sys
 run(int(sys.argv[1]))
