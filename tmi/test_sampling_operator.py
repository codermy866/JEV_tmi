"""CPU verification without patient caches. Run from tmi/ with unittest."""
import unittest
from itertools import combinations

import torch as t
from sampling_operator import METHODS, SamplingHead, SamplingPool, mask_covariance, sensitivity_ratio


class TestSampling(unittest.TestCase):
    def setUp(self):
        t.manual_seed(418)
        self.a, self.v = [t.randn(3, 12, 10, dtype=t.double, requires_grad=True)
                          for _ in range(2)]

    def test_covariance(self):
        rows = []
        for subset in combinations(range(10), 5):
            x = -t.ones(10, dtype=t.double)
            x[list(subset)] = 1
            rows.append(x)
        x = t.stack(rows)
        t.testing.assert_close(x.T @ x / 252, mask_covariance(10, 'site'))
        s = mask_covariance(10, 'spatial')
        self.assertGreater(t.linalg.eigvalsh(s).min().item(), -1e-12)
        self.assertLess(s.sum(1).abs().max().item(), 1e-12)
        self.assertGreater(s[0, 2].item(), s[0, 9].item())

    def test_invariance(self):
        a, v = self.a, self.v
        for method in ('si_fullvar', 'kl_spatial_si'):
            head = SamplingHead(method)
            z, r = head(a, v)
            for scale in (-3., 1e-7, 1000.):
                zz, rr = head(a, v * scale)
                t.testing.assert_close(zz, z * scale)
                t.testing.assert_close(rr, r)
            _, zero = head(a, v * 0 + .3)
            self.assertEqual(zero.item(), 0.)
            self.assertTrue(t.isfinite(t.autograd.grad(zero, a)[0]).all())

    def test_solver(self):
        a, v = self.a, self.v
        base = a.flatten(1).softmax(1).reshape_as(a)
        _, w0, _ = SamplingPool(strength=0)(a, v, True)
        t.testing.assert_close(base, w0)
        z, w, gap = SamplingPool(steps=100)(a, v, True)
        self.assertGreater(w.min().item(), 0.)
        t.testing.assert_close(w.sum((1, 2)), t.ones_like(z))
        self.assertLess(gap.abs().max().item(), 1e-10)
        self.assertGreater((base - w).abs().max().item(), 1e-6)

    def test_gradcheck(self):
        a, v = [t.randn(1, 2, 4, dtype=t.double, requires_grad=True) for _ in range(2)]
        head = SamplingHead('kl_spatial_si', frames=4, steps=5)
        self.assertTrue(t.autograd.gradcheck(head, (a, v)))
        z, loss = head(a, v)
        g, = t.autograd.grad(z.sum(), a)
        t.testing.assert_close(loss, .1 * sensitivity_ratio(g).mean())

    def test_train_eval(self):
        for name in METHODS:
            head = SamplingHead(name)
            a, v = [x.detach().float().requires_grad_() for x in (self.a, self.v)]
            z, r = head(a, v)
            (z.square().mean() + r).backward()
            for x in (a, v):
                self.assertTrue(t.isfinite(x.grad).all())
            with t.inference_mode():
                pred, cost = head.eval()(a, v)
                t.testing.assert_close(pred, z)
                self.assertEqual(cost.item(), 0.)


if __name__ == '__main__':
    t.set_num_threads(1)
    unittest.main()
