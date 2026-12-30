"""Numerical counterexample for Linear, and gradient and conservation checks."""
import numpy as np
import torch
from torch.nn import functional as F
from .loss import adjust, direction, objective, batch


def test(device):
    rng = np.random.default_rng(232)
    for n in (1,2,7,17,64):
        for _ in range(8):
            h = rng.integers(4,size=n)
            M = torch.tensor(np.unique(h)[:,None]==h,device=device).double()
            y = rng.integers(2,size=n)
            b = rng.normal(size=n)
            z = torch.tensor(rng.normal(size=n),device=device,requires_grad=True)
            f = z+torch.tensor(b,device=device)
            Y = torch.tensor(y,device=device).double()
            d = torch.tensor(direction(b,y,h),device=device)
            prob = objective(f,Y,batch(b,y,h,'Total',device))[0]
            diff = torch.autograd.grad(n*(prob-F.binary_cross_entropy_with_logits(f,Y)),z)[0]
            proj = (M @ diff/M.sum(1)) @ M
            torch.testing.assert_close(d,proj,atol=1e-10,rtol=1e-10)
            assert d.norm()<=diff.norm()+1e-10
            torch.testing.assert_close(M @ d,M @ diff)
            assert abs(d.sum().item())<1e-9
            for linear in (False,True):
                v = adjust(z,d,linear)
                if not linear:
                    assert v>=0
                torch.testing.assert_close(adjust(z+5,d,linear),v)
                grad = torch.autograd.grad(v,z)[0]
                torch.testing.assert_close((M @ grad/M.sum(1)) @ M,grad)
                zero = torch.zeros_like(z,requires_grad=True)
                torch.testing.assert_close(torch.autograd.grad(adjust(zero,d,linear),zero)[0],d)
            torch.testing.assert_close(torch.tensor(direction(np.zeros(n),y,h)),
                                       torch.tensor(direction(b,y,h,True)))
    y = np.array([1,1,0,0,0,0])
    h = np.array([0,0,0,1,1,1])
    d = torch.tensor(direction(np.zeros(6),y,h),device=device)
    z = torch.tensor([0,0,-120,0,0,0],device=device,dtype=torch.double)
    ce = F.binary_cross_entropy_with_logits(z,torch.tensor(y,device=device).double(),reduction='sum')
    assert ce+adjust(z,d,True)<-30 and ce+adjust(z,d,False)>0
    print(device,'projection, lower bound, global invariance, actual count derivative and counterexample pass')


if __name__=='__main__':
    test('cpu')
    if torch.cuda.is_available():
        test('cuda')
