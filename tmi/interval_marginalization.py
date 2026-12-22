import torch as t
from torch import nn
import math


class Marginal(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        i, j = t.triu_indices(10, 10)
        l = j - i + 1
        self.register_buffer("left", i)
        self.register_buffer("right", j + 1)
        self.register_buffer("length", l.float())
        self.register_buffer("prior", -(120 * (11 - l)).float().log())
        self.register_buffer(
            "perm", t.rand(12, 10, generator=t.Generator().manual_seed(876)).argsort(-1)
        )
        self.register_buffer("offset", t.zeros(55))
        self.register_buffer("den", t.ones(55))
        self.temp = nn.Parameter(t.ones(()))

    def sums(self, d):
        cs = t.nn.functional.pad(d.cumsum(2), (1, 0))
        return cs[:, :, self.right] - cs[:, :, self.left]

    @t.no_grad()
    def estimate(self, d):
        a = self.sums(d)
        if self.kind == "background":
            self.offset.copy_(a.mean((0, 1)))
            self.den.copy_(a.std((0, 1)).clamp_min(0.1))
        elif self.kind == "corr":
            self.den.copy_((a.std((0, 1)) / d.std().clamp_min(1e-4)).clamp_min(0.25))

    def forward(self, d):
        k = self.kind
        f = d.flatten(1)
        if k == "mean":
            return f.mean(1), None
        if k == "max":
            return f.amax(1), None
        if k == "att":
            return ((f * self.temp).softmax(1) * f).sum(1), None
        if k == "top":
            return f.topk(6).values.mean(1), None
        if k == "single":
            return f.logsumexp(1) - math.log(120), None
        if k == "random":
            d = d.gather(2, self.perm.expand_as(d))
        a = self.sums(d)
        if k == "average":
            a = a / self.length
        elif k in ["norm", "random", "multi"]:
            a = a / self.length.sqrt()
        elif k in ["corr", "background"]:
            a = (a - self.offset) / self.den
        w = a + self.prior
        site = w.logsumexp(2)
        if k == "multi":
            i, j = t.triu_indices(12, 12, 1, device=d.device)
            return (site[:, i] + site[:, j]).logsumexp(1) + 2 * math.log(12) - math.log(
                66
            ), None
        return site.logsumexp(1), w.flatten(1).softmax(1)
