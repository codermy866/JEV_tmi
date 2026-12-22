"""Real training-only sanity check. No predictions written."""
import structured_base as base
import site_budget as s
import torch as t
import numpy as np

t.backends.cuda.matmul.allow_tf32=False
X=base.loadX()
assert X.shape==(984,12,10,5120)
tr,te,x,edge,b,*_=base.split(X,*base.centers[:2])
assert not np.intersect1d(tr,te).size
i=tr[:8]
for m in s.MODELS:
    t.manual_seed(17)
    net=base.Scan(5120,m).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
    g=t.Generator(device='cuda').manual_seed(629)
    a,v=net(x[i])
    perm=t.randperm(120,generator=g,device='cuda')
    if m=='regroup':
        a,v=[q.flatten(1)[:,perm].reshape_as(q) for q in (a,v)]
    z=s.readout(m,a,v)
    if m in s.MODELS[:4]:
        w,_=base.pool(a,v)
        reg=base.penalty(w,v,z,'weighted' if m=='weighted' else 'fullvar',edge[i],None)*{'ABMIL':0,'fv50':5}.get(m,1)
    else:
        reg=s.regularizer(m,a,v,s.indices(5,'cuda'),g)
    loss=t.nn.functional.binary_cross_entropy_with_logits(b[i]+z,t.tensor(base.y[i],dtype=t.float32,device='cuda'))+reg
    loss.backward()
    norm=t.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
    assert norm>0 and t.isfinite(loss)
    opt.step()
    assert all(t.isfinite(p).all() for p in net.parameters())
    print(m,loss.item(),norm.item(),t.cuda.max_memory_allocated()/2**20)
