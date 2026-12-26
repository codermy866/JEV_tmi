import torch as t
from sampling_operator import *
t.manual_seed(17)
a,v=[t.randn(8,12,10,device='cuda',dtype=t.double,requires_grad=True) for i in range(2)]
for name in METHODS:
 h=SamplingHead(name).cuda()
 z,r=h(a,v)
 g=t.autograd.grad(z.mean()+r,(a,v),create_graph=True)
 assert all(t.isfinite(x).all() for x in g+t.autograd.grad(sum(x.square().sum() for x in g),(a,v)))
 if h.pool:
  _,w,gap=h.pool(a,v,True)
  assert w.min()>=0 and t.linalg.eigvalsh(h.pool.sigma).min()>-1e-10
  t.testing.assert_close(w.sum((1,2)),t.ones_like(z))
  assert t.isfinite(h.pool(a,t.ones_like(v))).all()
 t.testing.assert_close(h.eval()(a,v)[0],z)
 if h.si:t.testing.assert_close(h.train()(a,v*7)[1],r)
 print(name,float(r),float(g[0].norm()))
t.testing.assert_close(SamplingPool(strength=0).cuda()(a,v),(a.flatten(1).softmax(1)*v.flatten(1)).sum(1))
assert not t.equal(SamplingHead('kl_shuffled').pool.sigma,mask_covariance(10,'spatial'))
print('PASS CUDA')
