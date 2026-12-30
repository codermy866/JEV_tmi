"""Algebra and invariance checks. No test fixtures enter real results."""
from .models import checks,topology,source_data,forward,t,np
from .residual import residual,shifts
from scipy.special import expit
from scipy.optimize import brentq
from .train import b
def verify():
    checks()
    t.manual_seed(19)
    x=t.randn(3,12,10,32,dtype=t.float64)
    net=b.Net(32).double().eval()
    u=t.randn(3,32,dtype=t.float64)
    t.testing.assert_close(forward(net,x,shift=u),net(x+u[:,None,None]))
    for m in ('Site','Path'):
        kernel=topology(m,'cpu').double()
        # Linear projection and patient-preserving smoothing commute, up to float32 mass precision.
        a,v=forward(net,x,kernel)
        pre=net((kernel@x.flatten(1,2)).view_as(x))
        t.testing.assert_close(pre,(a,v),rtol=1e-6,atol=1e-7)
        flip=forward(net,x.flip(2),kernel)
        t.testing.assert_close((a,v),tuple(q.flip(2) for q in flip))
    off=np.linspace(-2,1,17)
    y=np.arange(len(off))%2
    d=residual(off,y)
    for i in range(len(y)):
        k=np.arange(len(y))!=i
        ref=brentq(lambda x:(expit(off[k]+x)-y[k]).sum()+x,-32,32)
        np.testing.assert_allclose(ref,d[i],atol=1e-8)
    np.testing.assert_allclose(shifts(off,y,np.zeros(len(y))),0.,atol=1e-9)
    print('offset root, translation and inference checks passed')
if __name__=='__main__':verify()
