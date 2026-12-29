"""Remove source hospital contrasts from the patient mean; no target fitting."""
import numpy as np
import torch as t
arms=['Oblique','Orthogonal','Random','Permuted','Unbalanced','Frame','NoVar']
def construct(mu,y,h,m):
    # mu is source-only and already standardized.
    groups=np.unique(h)
    h=h.copy()
    if m=='Permuted':
        rng=np.random.default_rng(813)
        for a in (0,1):
            pos=y==a
            h[pos]=rng.permutation(h[pos])
    means=t.stack([t.stack([mu[(h==c)&(y==l)].mean(0) for l in (0,1)]) for c in groups])
    d=(means[:,1]-means[:,0]).mean(0)[:,None]
    d=d/d.norm()
    centers=means.mean(1)
    if m=='Unbalanced':
        centers=t.stack([mu[h==c].mean(0) for c in groups])
    ref=centers.mean(0)
    C=(centers[1:]-centers[:1]).T
    if m=='Random':
        C=t.randn(C.shape,device=mu.device,dtype=mu.dtype,generator=t.Generator(device=mu.device).manual_seed(813))
    Q=t.linalg.qr(C,mode='reduced').Q
    B=Q if m=='Orthogonal' else Q-d@(d.T@Q)
    # L Q = I. L d = 0 for oblique projection.
    L=t.linalg.solve(B.T@Q,B.T)
    proj_d=Q@(L@d)
    err=float((L@Q-t.eye(Q.shape[1],device=Q.device)).abs().max())
    assert err<1e-8 and (m=='Orthogonal' or proj_d.norm()<1e-8)
    return ref,Q,L,dict(rank=Q.shape[1],idempotence=err,d_error=float(proj_d.norm()),
                         norm=float(t.linalg.svdvals(L).max()))
def apply(x,params,frame=False):
    ref,Q,L,_=params
    u=x if frame else x.mean((1,2),keepdim=True)
    return x-((u-ref)@L.T)@Q.T
def test():
    rng=t.Generator().manual_seed(813)
    x=t.randn((60,12,10,72),dtype=t.double,generator=rng)
    y=np.tile([0,1],30)
    groups=np.repeat([1,2,3],20)
    for m in arms:
        p=construct(x.mean((1,2)),y,groups,m)
        a=apply(x,p)
        t.testing.assert_close(a.diff(dim=2),x.diff(dim=2))
        t.testing.assert_close(apply(a,p),a)
        t.testing.assert_close(apply(x[:3],p),a[:3])
        t.testing.assert_close(apply(x+2*p[1][:,0],p),a)
    print('projection checks passed')
if __name__=='__main__': test()
