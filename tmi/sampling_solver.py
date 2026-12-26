import numpy as np,pandas as pd,torch as t,time
from scipy.optimize import minimize
from scipy.special import softmax,log_softmax
from sampling_operator import SamplingPool
from pathlib import Path
t.manual_seed(17)
a,v=t.randn(2,1,12,10,dtype=t.double)
a.requires_grad_()
f=a.detach().numpy().flatten()
u=v.numpy().flatten()
w0=softmax(f)
d=u-u@w0;d/=max(abs(d))
C=np.kron(np.eye(12),SamplingPool().sigma.numpy())*d[None,:]*d[:,None]
def solve(l):
 def fun(y):
  w=softmax(f+y)
  g=log_softmax(f+y)-log_softmax(f)
  r=g+2*l*C@w
  return w@(g+l*C@w),w*(r-w@r)
 opt=minimize(fun,np.zeros(120),jac=True,method='L-BFGS-B',options=dict(ftol=1e-16,gtol=1e-13,maxiter=5000))
 w=softmax(f+opt.x)
 r=opt.x+2*l*C@w
 return opt.fun,w,w@r-min(r)
out=[]
for l in [0,.1,.3,1,3,10,30]:
 ref,wref,rg=solve(l)
 last=1e9
 for k in [3,6,12,24,48]:
  h=SamplingPool(strength=l,steps=k)
  start=time.perf_counter()
  z,w,gap=h(a,v,True)
  elapsed=time.perf_counter()-start
  b=w.detach().numpy().flatten()
  r=np.log(b/w0)+2*l*C@b
  obj=b@(np.log(b/w0)+l*C@b)
  assert obj<=last+1e-12 and obj>=ref-1e-10 and obj-ref<=gap.item()+1e-9
  last=obj
  e=t.zeros_like(a);e[0,2,4]=1e-5
  err=abs(((h(a+e,v)-h(a-e,v))/2e-5).item()-t.autograd.grad(z,a)[0][0,2,4].item())
  assert err<1e-6
  out.append(dict(strength=l,steps=k,gap=gap.item(),ref_gap=rg,objective=obj,suboptimality=obj-ref,kkt=np.ptp(r),simplex_error=abs(b.sum()-1),weight_l1=sum(abs(b-w0)),reference_l1=sum(abs(b-wref)),logit_shift=abs((b-w0)@u),fd_error=err,fp16_error=abs(h(a.half(),v.half()).item()-z.item()),cpu_s=elapsed))
pd.DataFrame(out).to_csv('results/sampling_final/solver_convergence.csv',index=False)
