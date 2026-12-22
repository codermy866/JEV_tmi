"""One linear attention/value readout. All layouts use the same original 12x3 grid."""

import torch as t
import numpy as np
from cov_math import LAY, WIN, mass, solve

FOV = {
    "F01": [5],
    "F02": [6],
    "F03": [7],
    "F04": [0, 2, 1],
    "F05": [0, 1, 3],
    "F06": [8],
    "F07": [5, 5, 5],
    "F08": [9],
}
CTRL = [
    "mean",
    "area",
    "inverse",
    "random_mass",
    "coverage",
    "fullvar",
    "feature",
    "prediction",
    "diagonal",
    "rotation",
    "teacher",
    "covariance",
    "sampled",
    "region",
]
SITE = ["site05", "site10", "site25", "site50"]
METHODS = list(FOV) + CTRL + SITE


def grid():
    G = np.zeros((3, 36, 45))
    for k, layout in enumerate(LAY):
        for x in range(12):
            for y in range(3):
                for j in layout:
                    l, r = WIN[j]
                    if l <= x < r:
                        G[k, y * 12 + x, j * 9 + y * 3 + (x - l) // 2] = 1
    G /= G.sum(2, keepdims=True)
    for k, layout in enumerate(LAY):
        expected = mass([WIN[j] for j in layout])
        np.testing.assert_allclose(
            G[k].mean(0).reshape(5, 3, 3)[layout].sum(1).flatten(), expected
        )
    return G


class MIL:
    def __init__(self, dev):
        self.G = t.tensor(grid(), device=dev, dtype=t.float32)
        self.M = self.G.mean(1)
        self.uniform = (self.M > 0).float() / 27
        self.random = self.M.clone()
        rng = np.random.default_rng(17)
        self.inverse = self.uniform.clone()
        for k, layout in enumerate(LAY):
            mask = self.M[k] > 0
            self.random[k, mask] = self.M[k, mask][rng.permutation(27)]
            for i in layout:
                for j in range(9):
                    x = WIN[i][0] + 2 * (j % 3) + 1
                    self.inverse[k, i * 9 + j] /= sum(
                        WIN[u][0] <= x < WIN[u][1] for u in layout
                    )
        self.inverse /= self.inverse.sum(1, keepdim=True)
        self.mix = t.tensor(rng.integers(3, size=(12, 16)), device=dev)
        self.rot = t.tensor(rng.permutation(120 * 36 * 2), device=dev)
        self.sign = t.tensor(
            rng.choice([-1.0, 1.0], size=120 * 36 * 2), device=dev, dtype=t.float32
        )

    def __call__(self, u, m, teach=None, evaluate=False):
        # B x 120 x tokens x 2. Shift is common across every option of a patient.
        a, v = u.float().unbind(-1)
        if m == "mean":
            a = a * 0
        w = (a - a.amax((1, 2), keepdim=True).detach()).clamp_min(-60).exp()
        if m in FOV:
            return (w * v).sum((1, 2)) / w.sum((1, 2)), 0, {}
        M = {
            "mean": self.uniform,
            "area": self.uniform,
            "inverse": self.inverse,
            "random_mass": self.random,
        }.get(m, self.M)
        n = (w * v) @ M.T
        d = w @ M.T
        z = n.sum(1) / d.sum(1)
        base = z[:, 0]
        reg = 0
        info = {}
        if m == "fullvar":
            q = (
                120
                * (n[:, :, 0] - base[:, None] * d[:, :, 0])
                / d[:, :, 0].sum(1, True)
            )
            reg = 0.1 * q.view(-1, 12, 10).var(2, unbiased=False).mean()
        if m == "prediction":
            reg = 0.1 * z.var(1, unbiased=False).mean()
        if (
            m in ["feature", "covariance", "teacher", "rotation", "diagonal", "region"]
            or evaluate
        ):

            def align(weight, val):
                G = self.G.view(108, 45).T
                D = (weight @ G).view(-1, 120, 3, 36)
                N = ((weight * val) @ G).view_as(D)
                return N, D

            N, D = align(w, v)
            if m in ["feature", "covariance", "teacher", "rotation", "diagonal"]:

                def coord(N, D):
                    return (
                        t.stack([D.log(), N / D], -1)
                        .transpose(1, 2)
                        .reshape(len(u), 3, -1, 2)
                    )

                h = coord(N, D)
                center = h.mean(1)
                p = center[:, :, 0].softmax(-1)
                val = center[:, :, 1]
                g = t.stack([p * (val - (p * val).sum(1, True)), p], -1)
                if m == "teacher":
                    at, vt = teach.float().unbind(-1)
                    h = coord(
                        *align(
                            (at - at.amax((1, 2), keepdim=True)).clamp_min(-60).exp(),
                            vt,
                        )
                    )
                delta = h - h.mean(1, True)
                if m == "feature":
                    reg = 0.1 * delta.square().mean()
                else:
                    delta = delta.detach().flatten(2)
                    if m == "rotation":
                        delta = delta[:, :, self.rot] * self.sign
                    term = delta * g.flatten(1)[:, None]
                    linear = term.sum(-1)
                    reg = (
                        0.1
                        * (
                            term.square().sum(-1)
                            if m == "diagonal"
                            else linear.square()
                        ).mean()
                    )
                    if evaluate:
                        real = z - z.mean(1, True)
                        info.update(
                            linear_rmse=(linear - real).square().mean().sqrt(),
                            actual_rms=real.square().mean().sqrt(),
                            linear_rms=linear.square().mean().sqrt(),
                        )
        if m in SITE + ["sampled", "region"] or evaluate:
            ns, ds = [q.reshape(-1, 12, 10, 3).sum(2) for q in (n, d)]
            if m == "sampled":
                ix = self.mix[None].expand(len(u), -1, -1)
                ratio = ns.gather(2, ix).sum(1) / ds.gather(2, ix).sum(1)
                ratio = t.cat([ratio, z], 1)
                lo, hi = ratio.amin(1), ratio.amax(1)
            elif m == "region":
                nr, dr = [x.transpose(2, 3).reshape(len(u), -1, 3) for x in (N, D)]
                lo, hi = [solve(nr, dr, s) for s in [-1, 1]]
            else:
                lo, hi = [solve(ns, ds, s) for s in [-1, 1]]
            info.update(lo=lo, hi=hi)
            if evaluate:
                l, r = [solve(ns.double(), ds.double(), s, 16) for s in [-1, 1]]
                for bound, sign in [(l, -1), (r, 1)]:
                    res = (
                        (sign * (ns.double() - bound[:, None, None] * ds.double()))
                        .amax(2)
                        .sum(1)
                    )
                    assert res.abs().max() < 1e-7 and ds.min() > 0
                assert (l <= z.amin(1) + 1e-5).all() and (r >= z.amax(1) - 1e-5).all()
                if m == "region":
                    assert (lo <= l + 1e-5).all() and (hi >= r - 1e-5).all()
                ix = t.arange(9, device=u.device)

                # copy first window: naive attention, and exact grouped correction
                def copy(mt):
                    x = w[:, :, :27] * mt
                    return (
                        (x * v[:, :, :27]).sum((1, 2))
                        + ((x * v[:, :, :27])[:, :, ix]).sum((1, 2))
                    ) / (x.sum((1, 2)) + x[:, :, ix].sum((1, 2)))

                unit = M[0, :27].clone()
                unit[:9] /= 2
                info.update(
                    site_min=l,
                    site_max=r,
                    views=z,
                    copy_naive=copy(self.uniform[0, :27]),
                    plain=n[:, :, 0].sum(1) / d[:, :, 0].sum(1)
                    if m == "area"
                    else (w[:, :, :27] * v[:, :, :27]).sum((1, 2))
                    / w[:, :, :27].sum((1, 2)),
                    copy_group=copy(unit),
                )
        return base, reg, info
