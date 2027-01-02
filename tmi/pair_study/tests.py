"""Numerical checks only. No synthetic cases are used in study outcomes."""
from itertools import permutations
from math import factorial, log
import sys
import torch as t
import numpy as np
from .model import Paired, branch, loglift, log_mean_assignment, split_map, permute, losses, ARMS


def run(device):
    t.manual_seed(505)
    for k in range(1, 8):
        m = (t.rand((2, 2, k, k), device=device, dtype=t.double)*8-4).requires_grad_()
        orders = t.tensor(list(permutations(range(k))), device=device)
        v = m[..., t.arange(k, device=device), orders].sum(-1)
        ref = v.logsumexp(-1)-log(factorial(k))
        dp = log_mean_assignment(m)
        t.testing.assert_close(dp, ref, rtol=1e-11, atol=1e-11)
        grad = lambda f: t.autograd.grad(f.sum(), m, retain_graph=True)[0]
        t.testing.assert_close(grad(dp), grad(ref), rtol=1e-10, atol=1e-10)
    for k in (2, 5, 10, 12):
        x = (8*t.rand(4, 2, k, k, device=device)-4).requires_grad_()
        d = loglift(x)
        dd = loglift(x.double())
        t.testing.assert_close(d.double(), dd, atol=3e-6, rtol=1e-5)
        r = t.randperm(k, device=device)
        t.testing.assert_close(loglift(x[:, :, r][:, :, :, r]), d, atol=3e-6, rtol=1e-5)
        shift = x + t.rand_like(x[..., :1]) + t.rand_like(x[..., :1, :])
        t.testing.assert_close(loglift(shift), d, atol=3e-6, rtol=1e-5)
        assert branch(x[:, [0, 0]], "Exact")[0].abs().max() < 1e-6
        for value in [-4., 0., 4.]:
            t.testing.assert_close(loglift(t.full_like(x, value)), t.zeros_like(d))
        deriv = t.autograd.grad(d.sum(), x)[0]
        assert deriv.isfinite().all() and deriv.sum(-1).abs().max() < 1e-5
    for sizes in ((10,)*12, (4, 5, 7), (5,), (50,)*12):
        for block in [True, False]:
            a = split_map(sizes, block)
            np.testing.assert_allclose(a.sum(1), 1, atol=1e-6)
            assert ((a > 0).sum(0) == 1).all()
    x = t.randn(3, 12, 10, 5120, device=device)
    idx = t.stack([t.randperm(12, device=device) for _ in x])
    for mode in ARMS:
        net = Paired(mode).to(device)
        loss, _ = losses(net, x, x.new_zeros(3), x.new_tensor([1.,0.,1.]), idx)
        loss.backward()
        for p in net.parameters():
            assert p.grad is not None and p.grad.isfinite().all()
        with t.no_grad():
            net.eval()
            z, d, _, _, ext = net(x, idx, replay=True)
            other = x.clone()
            other[:, :, 1::2] = x[:, :, 1::2].gather(1,idx[:,:,None,None].expand(-1,-1,5,5120))
            z1, d1, *_ = net(other, idx)
            t.testing.assert_close(z, z1, atol=2e-6, rtol=1e-5)
            if mode == "Marginal":
                t.testing.assert_close(d1, d, atol=2e-6, rtol=1e-5)
            if mode == "Exact":
                t.testing.assert_close(z1+d1, ext['Swap'], atol=3e-6, rtol=1e-5)
            assert (net(x[:, :1], idx[:, :1]*0, (10,))[1] == 0).all()
    print('PASS',device,'enumeration, gradients, shifts, permutations, split masks, eight heads and one-site fallback')


if __name__ == "__main__":
    t.set_num_threads(1)
    run(sys.argv[1])
