import torch as t
from sampling_operator import SamplingHead,METHODS
from jev_interval import pool,penalty
EXTRA='global fixed fv5 entropy temp l2 smooth stable alternating window balanced'.split()
def extra(net,m,a,v,x):
    if m in ['alternating','window','balanced']:
        return net.special(a,v)
    w,z=pool(a/2 if m=='temp' else a,v)
    q=120*w*(v-z[:,None,None])
    r=0.
    if m=='global':r=q.square().mean()
    if m=='fixed':r=q.flatten(1)[:,net.perm].reshape_as(q).var(-1,unbiased=False).mean()
    if m=='fv5':r=5*q.var(-1,unbiased=False).mean()
    if m=='entropy':r=(w*w.clamp_min(1e-12).log()).sum((1,2)).mean()
    if m=='l2':r=z.square().mean()
    if m=='smooth':r=a.diff(dim=-1).square().mean()
    if m=='stable':r=(q.diff(dim=-1)).square().mean()
    return z,.1*r
def setup(net,m):
    net.perm=t.randperm(120,generator=t.Generator().manual_seed(721))
    if m in ['alternating','window','balanced']:
        net.special=SamplingHead('kl_spatial')
        s=t.arange(10)
        d=t.stack([2*((s>=i)&(s<i+5)).double()-1 for i in range(6)])
        u=2*(s%2).double()-1
        A=u[:,None]*u
        B=d.T@d/6
        net.special.pool.sigma={'alternating':A,'window':B,'balanced':(A+B)/2}[m]
