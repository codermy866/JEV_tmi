"""Parameter-free interventions on the preactivation of the frozen-input MIL head."""
import numpy as np
import torch as t
from torch import nn

def topology(mode,device):
    n=120
    unit=t.eye(n,device=device)
    b=t.kron(t.eye(12,device=device),t.ones((10,10),device=device)/10)
    rng=t.Generator().manual_seed(811)
    if mode=='Patient':
        b=t.full_like(unit,1/n)
    if mode=='Fake':
        k=t.randperm(n,generator=rng)
        b=b[k][:,k]
    if mode in ('Path','PathPrior','Scramble'):
        u=t.arange(10,device=device)
        a=t.eye(10,device=device)
        # Reflecting boundary by putting the missing edge mass on the endpoint.
        b=t.kron(t.eye(12,device=device),(a[(u-1).clamp(min=0)]+a[(u+1).clamp(max=9)])/2)
        if mode=='Scramble':
            k=(t.rand((12,10),generator=rng).argsort(1)+10*t.arange(12)[:,None]).flatten()
            b=b[k][:,k]
    return (unit+b)/2

spatial=['Site','Path','Patient','Fake','Scramble','SiteOnly','SitePrior','PathPrior']
main=['Site','Path','Prior','Shrink','Counter','SitePrior','PathPrior']
arms=main+['Fake','Patient','Scramble','SiteOnly']
def source_data(mu,h,y):
    # All inputs are restricted to training hospitals and rows.
    hospitals=np.unique(h)
    means=t.stack([t.stack([mu[(h==c)&(y==lab)].mean(0) for lab in [0,1]]) for c in hospitals])
    def odds(y):return np.log((np.sum(y==1)+.5)/(np.sum(y==0)+.5))
    delta=np.array([odds(y[h==c])-odds(y) for c in hospitals])
    return means.mean(1),np.searchsorted(hospitals,h),delta

def forward(net,x,kernel=None,shift=None):
    h=net.proj[0](x)
    if shift is not None:
        # Exact feature translation before the nonlinear layers, without expanding a shift over frames.
        h=h+nn.functional.linear(shift,net.proj[0].weight)[:,None,None]
    if kernel is not None:
        h=(kernel@h.flatten(1,2)).reshape_as(h)
    for layer in list(net.proj)[1:]:
        h=layer(h)
    return net.att(h).squeeze(-1),net.value(h).squeeze(-1)

def checks():
    for m in spatial:
        K=topology(m,'cpu')
        t.testing.assert_close(K,K.T)
        t.testing.assert_close(K.sum(1),t.ones(120))
        assert float(t.linalg.eigvalsh(K).min())>-1e-5
    p=topology('Path','cpu')
    k=t.arange(120).reshape(12,10).flip(1).flatten()
    t.testing.assert_close(p,p[k][:,k])
    for x,y in [('Path','Scramble'),('Site','Fake')]:
        t.testing.assert_close(t.linalg.eigvalsh(topology(x,'cpu')),t.linalg.eigvalsh(topology(y,'cpu')))
    print('kernel symmetry, mass, spectrum and reversal checks passed')
if __name__=='__main__':checks()
