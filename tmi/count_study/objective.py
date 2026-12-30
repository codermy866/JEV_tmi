"""Conditional Bernoulli likelihood and source-only count targets."""
from functools import lru_cache

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F


def clinical_counts(off, y, groups, mode):
    """Row g contains P(K_g=k|b), optionally conditional on the batch total."""
    grid = np.arange(len(y) + 1)
    membership = np.unique(groups)[:, None] == groups[None, :]
    rows = []
    for member in membership:
        p = np.ones(1)
        for x in off[member]:
            p = np.convolve(p, [expit(-float(x)), expit(float(x))])
        rows.append(p)
    k = int(sum(y))
    soft = np.zeros((len(rows), len(grid)))
    for g, p in enumerate(rows):
        if mode in ('Total', 'ShuffleT'):
            rest = np.ones(1)
            for j, other in enumerate(rows):
                if g != j:
                    rest = np.convolve(rest, other)
            r = k - np.arange(len(p))
            ok = (r >= 0) & (r < len(rest))
            p = p * np.where(ok, rest[r.clip(0, len(rest) - 1)], 0)
            p /= p.sum()
        if mode != 'Drop':
            soft[g, :len(p)] = p
    if mode in ('Total', 'ShuffleT'):
        assert abs((soft @ grid).sum() - k) < 1e-8
    elif mode == 'Drop':
        assert not soft.any()
    else:
        assert mode in ('Anchor', 'ShuffleA')
        assert abs((soft @ grid).sum() - expit(off.astype(float)).sum()) < 1e-8
    obs = (membership @ y.astype(int)).astype(int)
    return membership, obs, soft


def batch(off, y, groups, mode, device):
    mask, obs, soft = clinical_counts(off, y, groups, mode)
    support = np.arange(len(y) + 1) <= mask.sum(1, keepdims=True)
    return tuple(torch.as_tensor(x, device=device) for x in (mask, obs, soft, support))


@lru_cache(None)
def indices(width, device):
    a = torch.arange(width, device=device)
    return (a[:, None] + a[None, :]).flatten()


def distribution(f, mask):
    """Multiply Bernoulli PGFs by a balanced tree of polynomial convolutions."""
    f = f.double()
    p = mask * f.sigmoid()
    q = torch.where(mask, (-f).sigmoid(), 1.)
    x = torch.stack([q, p], dim=-1)
    n = len(f)
    pad = (1 << (n - 1).bit_length()) - n
    if pad:
        unit = x.new_tensor([1., 0.]).expand(len(mask), pad, 2)
        x = torch.cat((x, unit), dim=1)
    while x.shape[1] > 1:
        v = (x[:, ::2, :, None] * x[:, 1::2, None, :]).flatten(2)
        ix = indices(x.shape[-1], x.device)
        dst = v.new_zeros((*v.shape[:2], 2 * x.shape[-1] - 1))
        x = dst.scatter_add_(2, ix.expand_as(v), v)
    return x[:, 0, :n + 1]


def objective(f, y, data):
    mask, obs, soft, support = data
    pmf = distribution(f, mask)
    # All infeasible coefficients vanish identically. Any underflow on the
    # feasible support must fail the run, never clip a training contribution.
    logp = torch.where(support, pmf, 1.).log()
    observed = logp.gather(1, obs[:, None]).sum()
    ce = F.binary_cross_entropy_with_logits(f.double(), y.double(), reduction='sum')
    cond = (ce + observed) / len(y)
    count = -(soft * logp).sum() / len(y)
    return cond + count, cond, count
