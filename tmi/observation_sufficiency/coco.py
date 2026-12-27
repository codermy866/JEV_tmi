"""CoCoMIL CAP+SOE adaptation of arXiv 2612.40613, binary independent-frame head."""
from .data import *
import math,time
from native_stats import scalar
from torch.nn import functional as F
from functools import lru_cache
@lru_cache(None)
def increments(n,device):
 k=math.ceil(.1205*n)
 return t.tensor([math.comb(n-j-1,k-1)/math.comb(n,k) for j in range(n)],device=device,dtype=t.double)
def cap(a):
 x,i=a.double().sort(1,descending=True);q=x.softmax(1)
 n=q.size(1);d=increments(n,q.device)
 with t.no_grad():
  ix=t.arange(n,device=q.device)
  start=t.zeros_like(q[:,:1],dtype=t.long);parts=[]
  for _ in range(n):
   live=ix>=start
   r=(q*live).cumsum(1)/(d*live).cumsum(1).clamp_min(1e-100)
   end=r.argmax(1,keepdim=True)
   mask=live&(ix<=end)
   parts.append((mask,(mask*d).sum(1,keepdim=True)))
   start=t.where(start<n,end+1,start)
   if (start==n).all():break
 w=sum(mask*q*mass/(mask*q).sum(1,keepdim=True).clamp_min(1e-100) for mask,mass in parts)
 return t.zeros_like(w).scatter(1,i,w)
def tests():
 t.manual_seed(47)
 for n in [10,60,120]:
  a=t.randn(40,n,dtype=t.double)*6;w=cap(a)
  assert (w.sort(descending=True).values.cumsum(1)<=increments(n,'cpu').cumsum(0)+1e-10).all()
  assert (w.sum(1)-1).abs().max()<1e-10
  assert t.allclose(cap(a*0),t.ones_like(w)/n)
 assert t.autograd.gradcheck(cap,(a[:1].requires_grad_(),))
def run():
 tests()
 x0=t.tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
 y=t.tensor(Y:=b.y,device='cuda',dtype=t.float32)
 rows=[]
 for c in b.centers:
  tr,te,x,_,off,*_=b.split(x0,c,'outer')
  for s in seeds:
   dest=cache/f'coco-{c}-{s}.npz'
   if not dest.exists():
    start=time.time();t.manual_seed(s);rng=np.random.default_rng(s);net=b.Net(x.shape[-1]).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
    t.cuda.reset_peak_memory_stats()
    for ep in range(20):
     order=rng.permutation(tr)
     for j in range(0,len(tr),64):
      i=order[j:j+64];h=net.proj(x[i]);v=net.value(h).flatten(1)
      a=net.att(h).flatten(1);ae=net.att(h.detach()).flatten(1)
      w,we=cap(t.cat([a,ae])).chunk(2)
      z=off[i]+(w*v).sum(1)
      loss=F.softplus((1-2*y[i])*z).mean()+.1*(we*we.log()).sum(1).mean()
      assert loss.isfinite()
      opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    net.eval()
    with t.no_grad():
     a,v=net(x[te]);z=off[te]+(cap(a.flatten(1))*v.flatten(1)).sum(1)
     assert z.isfinite().all()
     tmp=dest.with_suffix('.tmp.npz')
     np.savez(tmp,z=z.cpu().numpy(),ids=te,a=a.cpu().numpy(),v=v.cpu().numpy(),off=off[te].cpu().numpy(),start=start,end=time.time(),peak=t.cuda.max_memory_allocated()/2**20)
     tmp.replace(dest)
   with np.load(dest) as f:
    assert np.array_equal(te,f['ids'])
    rows.append(dict(center=c,seed=s,start=float(f['start']),end=float(f['end']),peak=float(f['peak']),**scalar(Y[te],f['z'])))
    print(c,s,flush=True)
  del x
 pd.DataFrame(rows).to_csv(out/'coco_adaptation.csv',index=False)
if __name__=='__main__':run()
