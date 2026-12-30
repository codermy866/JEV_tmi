from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from .objective import batch, distribution, objective


def tests(device):
    for n in (1, 5, 8):
        rng = np.random.default_rng(1234 + n)
        h = rng.integers(0, 3, n)
        b = rng.normal(size=n)
        y = rng.integers(0, 2, n)
        f = torch.tensor(rng.normal(size=n), device=device, requires_grad=True)
        Y = torch.tensor(y, device=device).double()
        states = np.array(list(product([0, 1], repeat=n)))
        for mode in ('Anchor', 'Total', 'Drop'):
            data = batch(b, y, h, mode, device)
            mask, obs, soft, _ = data
            val, cond, _ = objective(f, Y, data)
            pmf = distribution(f, mask)
            truth = torch.as_tensor(states, device=device).double()
            prob = (truth @ f).softmax(0)
            target = states @ b
            if mode == 'Total':
                target[states.sum(1) != y.sum()] = -np.inf
            target = np.exp(target - target.max())
            target /= target.sum()
            cnt = states @ mask.cpu().numpy().T
            for j in range(len(mask)):
                q = F.one_hot(torch.tensor(cnt[:, j], device=device), n + 1).double()
                torch.testing.assert_close(pmf[j], prob @ q)
                if mode != 'Drop':
                    np.testing.assert_allclose(soft[j].cpu(), target @ q.cpu().numpy(), atol=1e-12)
            ok = (cnt == obs.cpu().numpy()).all(1)
            ref = (torch.logsumexp(truth[ok] @ f, 0) - Y @ f) / n
            torch.testing.assert_close(cond, ref)
            shift = torch.as_tensor(h, device=device) * 2. - 1.
            torch.testing.assert_close(objective(f + shift, Y, data)[1], cond)
            grad = torch.autograd.grad(val, f, retain_graph=True)[0]
            if mode == 'Drop':
                torch.testing.assert_close(mask.double() @ grad, torch.zeros_like(obs).double())
            if mode == 'Total':
                torch.testing.assert_close(grad.sum(), (f.sigmoid() - Y).mean())
            assert torch.autograd.gradcheck(lambda a: objective(a, Y, data)[0], f)
        pooled = batch(b, y, h * 0, 'Total', device)
        torch.testing.assert_close(objective(f, Y, pooled)[0], F.binary_cross_entropy_with_logits(f, Y))
    for k in (0, 1):
        y = np.full(64, k)
        a = batch(np.zeros(64), y, np.arange(64) % 3, 'Total', device)
        f = torch.linspace(-20, 20, 64, device=device, dtype=torch.double, requires_grad=True)
        v, c, _ = objective(f, torch.tensor(y, device=device), a)
        assert abs(c.item()) < 1e-10 and torch.isfinite(torch.autograd.grad(v, f)[0]).all()
    print(device, 'enumeration, conditioning, shift invariance, gradients, endpoint checks passed')


if __name__ == '__main__':
    tests('cpu')
    if torch.cuda.is_available():
        tests('cuda')
