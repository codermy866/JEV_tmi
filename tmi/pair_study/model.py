"""One-to-one assignment evidence for paired half-scans, without location tokens."""
import math
from functools import lru_cache
from itertools import combinations

import numpy as np
import torch
from torch.nn import functional as F
from jev_interval import Net, pool, penalty

ARMS = ("FullVar", "Exact", "Shuffle", "Marginal", "Plain", "Rows", "Diag", "Blocks")
REPLAYS = ("Off", "Swap", "Cut")


@lru_cache(None)
def edges(k, device):
    """Index maps for the cardinality layers of the subset DP."""
    prev = {(): 0}
    levels = []
    for size in range(1, k + 1):
        cols = list(combinations(range(k), size))
        parents = [prev[s[:j] + s[j+1:]] for s in cols for j in range(size)]
        levels.append((torch.tensor(parents, device=device),
                       torch.tensor(cols, device=device).flatten()))
        prev = {s: i for i, s in enumerate(cols)}
    return levels


def log_mean_assignment(m):
    """log(perm(exp(m))/k!). Bounded entries keep all DP averages in exp(±48)."""
    k = m.shape[-1]
    assert 1 <= k <= 12 and m.shape[-2] == k
    if k == 1:
        return m[..., 0, 0]
    e = m.flatten(0, -3).exp()
    prev = e[:, 0, :]
    for r, (parents, cols) in enumerate(edges(k, m.device)[1:], start=1):
        term = prev.index_select(1, parents) * e[:, r, :].index_select(1, cols)
        prev = term.reshape(len(e), -1, r + 1).mean(-1)
    return prev.log().reshape(m.shape[:-2])


def loglift(m, rows=False):
    k = m.shape[-1]
    diag = m.diagonal(dim1=-2, dim2=-1).mean(-1)
    if rows:
        z = (m.logsumexp(-1).mean(-1) + m.logsumexp(-2).mean(-1)) / 2 - math.log(k)
    else:
        z = log_mean_assignment(m) / k
    return diag - z


def split_map(sizes, block=False):
    """Each row of split_map averages one half of a contiguous site stack."""
    k, n = len(sizes), sum(sizes)
    a = np.zeros((2, k, n), np.float32)
    start = 0
    for j, count in enumerate(sizes):
        assert count >= 2
        ind = np.arange(count)
        first = (ind < (count+1)//2) if block else (ind % 2 == 0)
        for p, mask in enumerate((first, ~first)):
            a[p, j, start + ind[mask]] = 1 / mask.sum()
        start += count
    return a.reshape(2*k, n)


@lru_cache(None)
def maps(sizes, block, device):
    return torch.as_tensor(split_map(sizes, block), device=device)


def permute(x, ind):
    return x.gather(1, ind[..., None].expand(-1, -1, x.size(-1)))


def branch(m, mode):
    if mode == "Plain":
        l = loglift(m.mean(1))
        return l, torch.stack([l, l], 1)
    l = loglift(m, rows=(mode == "Rows"))
    if mode == "Diag":
        gap = m.diagonal(dim1=-2, dim2=-1).mean(-1)
    else:
        gap = l
    return gap[:, 1] - gap[:, 0], l


class Paired(Net):
    def __init__(self, mode):
        super().__init__(5120)
        self.mode = mode
        if mode != "FullVar":
            self.match = torch.nn.Linear(256, 64)

    def matrix(self, h, v, sizes, idx, mode):
        mapper = maps(sizes, mode == "Blocks", h.device)
        parts = (mapper @ h).chunk(2, dim=1)
        a, b = parts
        if mode == "Shuffle":
            b = permute(b, idx)
        if mode == "Marginal":
            # Pair ranks without access to the true location relationship.
            sa, sb = (mapper @ v.unsqueeze(-1)).squeeze(-1).chunk(2, dim=1)
            a = permute(a, sa.argsort(dim=1, descending=True))
            b = permute(b, sb.argsort(dim=1, descending=True))

        def embed(x):
            p = self.match(x).view(len(x), len(sizes), 2, 32).transpose(1, 2)
            return F.normalize(p, dim=-1)

        return 4 * (embed(a) @ embed(b).transpose(-1, -2))

    def forward(self, x, idx, sizes=(10,)*12, replay=False):
        h = self.proj(x)
        a, v = self.att(h).squeeze(-1), self.value(h).squeeze(-1)
        w, z = pool(a, v)
        if self.training:
            reg = penalty(w, v, z, "fullvar", None, None)
        else:
            reg = torch.zeros_like(z)
        l, delta = z.new_zeros(len(z), 2), torch.zeros_like(z)
        extra = {}
        if self.mode != "FullVar" and len(sizes) >= 2:
            h, v = h.flatten(1, 2), v.flatten(1)
            m = self.matrix(h, v, sizes, idx, self.mode)
            delta, l = branch(m, self.mode)
            if self.mode == "Exact" and replay:
                # Permuting columns preserves the partition function exactly.
                shifted = m.gather(3, idx[:, None, None, :].expand_as(m))
                gap = (shifted-m).diagonal(dim1=-2, dim2=-1).mean(-1)
                extra["Swap"] = z + delta + gap[:, 1] - gap[:, 0]
                extra["Cut"] = z + branch(self.matrix(h, v, sizes, idx, "Blocks"), "Exact")[0]
        if self.mode == "Exact" and replay:
            extra["Off"] = z
            if len(sizes) < 2:
                extra.update(Swap=z, Cut=z)
        return z, delta, l, reg, extra


def losses(model, x, o, label, idx):
    z, d, l, r, _ = model(x, idx)
    ce = F.binary_cross_entropy_with_logits(o + z + d, label)
    aux = -0.1 * l.gather(1, label.long()[:, None]).mean()
    return ce + r + aux, torch.stack([ce.detach(), r.detach(), aux.detach(), d.detach().square().mean()])
