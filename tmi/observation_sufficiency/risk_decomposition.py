from .conditional_risk import *
from .directional_influence import quadratic,var
from .gradient_projection import project
from .constrained_learning import dual
from .structured_window_solver import window
from .solver import worst
import itertools,math
def test():
 t.manual_seed(42);t.set_default_dtype(t.float64)
 w=t.rand(3,2,5);v=t.randn_like(w);x=v.clone().requires_grad_()
 for k in range(1,6):
  for gap in [True,False]:
   l=5-k if gap else k;sets=[]
   for i,j in itertools.product(range(6-l),repeat=2):
    mask=t.zeros_like(w);mask[:,0,i:i+l]=1;mask[:,1,j:j+l]=1
    if gap:mask=1-mask
    sets.append(((w*v*mask).sum((1,2))/(w*mask).sum((1,2))))
   t.testing.assert_close(window(w,v,k,gap),t.stack(sets).amin(0))
 for u in [v,v*0,v*100,v*.01,v+1e4,v*0-100]:
  r=worst(w,u,[1,3,5])
  t.testing.assert_close(worst(w,u+1,[1,3,5]),r+1)
 assert t.autograd.gradcheck(lambda x:window(w,x,3),(x,))
 d=t.rand_like(w)
 for pdp in [True,False]:
  assert t.allclose(quadratic(x,t.ones_like(x),pdp),var(x))
  assert t.autograd.gradcheck(lambda x:quadratic(x,d,pdp),(x,))
 for alpha in [.8,.9,.95]:
  a=t.randn(27,2,requires_grad=True)
  assert t.autograd.gradcheck(lambda a:cvar(a,alpha),(a,))
  for col in a.T:
   ref=min(h+(col-h).relu().mean()/(1-alpha) for h in col)
   assert abs(ref-cvar(col[:,None],alpha)[0])<1e-10
 c=t.randn(40);s=-c+t.randn(40)*.01
 assert (project(c,s)-c)@c>=-1e-10
 assert dual(t.zeros(2),t.tensor([-1.,1.])).tolist()==[0.,.05]
 for bad in [w*0,w.clone()]:
  bad[:,0]=0
  try:window(bad,x,3);raise AssertionError
  except ValueError:pass
 a=t.zeros_like(w);a[:,:,0]=80
 assert t.isfinite(window(a.softmax(-1),v,3)).all()
 q=t.arange(10,dtype=t.double)
 samples=t.tensor(list(itertools.combinations(range(10),5)))
 assert t.allclose(q[samples].mean(1).var(unbiased=False),q.var(unbiased=False)/9)
 print('PASS windows, gap, degeneracy, gradients, CVaR, projection, covariance')
if __name__=='__main__':test()
