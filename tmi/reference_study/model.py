"""Global, between-site and within-site components of the same frozen feature."""
import numpy as np
import torch

ARMS = ("FullVar", "Center", "Shared", "Within", "LeaveSite", "Fake")
SIZES = (10,)*12


def transform(x, arm, seed, sizes=SIZES):
    """Input is unclipped standardized B x sum(sizes) x D, in acquisition order."""
    assert arm in ARMS and x.ndim == 3 and x.size(1) == sum(sizes) and min(sizes)>0
    if arm == "FullVar":
        return x
    center = x.mean(1, keepdim=True)
    if arm == "Shared":
        return center.expand_as(x)
    if arm == "Center" or len(sizes)==1:
        return x-center
    order = None
    if arm == "Fake":
        order = np.random.default_rng(39511+seed).permutation(x.size(1))
        x = x[:, order]
    if len(set(sizes))==1:
        a=x.unflatten(1, (len(sizes),sizes[0]))
        site=a.mean(2,keepdim=True)
        ref=site if arm=="Within" else center[:,None]+(center[:,None]-site)/(len(sizes)-1)
        out=(a-ref).flatten(1,2)
    else:
        parts=[]
        for v in x.split(sizes,dim=1):
            ref=v.mean(1,keepdim=True) if arm=="Within" else (
                center*x.size(1)-v.sum(1,keepdim=True))/(x.size(1)-v.size(1))
            parts.append(v-ref)
        out=torch.cat(parts,dim=1)
    return out if order is None else out[:,np.argsort(order)]


def inputs(x,arm,seed,sizes=SIZES):
    return transform(x,arm,seed,sizes).clamp(-6.,6.)


def check():
    torch.manual_seed(101)
    for sizes in (SIZES,(5,10,3),(5,), (2,2)):
        x=torch.randn(4,sum(sizes),7,dtype=torch.double,requires_grad=True)
        shift=torch.randn(4,1,7,dtype=x.dtype)
        for arm in ARMS:
            z=transform(x,arm,17,sizes)
            assert torch.isfinite(torch.autograd.grad(z.square().sum(),x)[0]).all()
            if arm not in ("Shared","FullVar"):
                torch.testing.assert_close(z,transform(x+shift,arm,17,sizes))
        torch.testing.assert_close(transform(x,"Center",17,sizes)+transform(x,"Shared",17,sizes),x)
        a=transform(x,"Within",17,sizes)
        q=transform(x,"LeaveSite",17,sizes)
        for k,v in enumerate(x.split(sizes,dim=1)):
            i=sum(sizes[:k])
            torch.testing.assert_close(a[:,i:i+len(v[0])],v-v.mean(1,keepdim=True))
            other=torch.cat((x[:,:i],x[:,i+sizes[k]:]),dim=1) if len(sizes)>1 else x
            torch.testing.assert_close(q[:,i:i+sizes[k]],v-other.mean(1,keepdim=True))
        perm=np.random.default_rng(39511+17).permutation(x.size(1))
        torch.testing.assert_close(transform(x,"Fake",17,sizes)[:,perm],
                                   transform(x[:,perm],"LeaveSite",17,sizes))
    print("PASS reconstruction, translation, variable length, complement, permutation and gradient")


if __name__=='__main__':
    check()
