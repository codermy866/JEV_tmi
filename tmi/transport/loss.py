"""A score-level group contrast with no within-group gradient contrasts."""
import numpy as np
import torch
from torch.nn import functional as F
from count_study.objective import clinical_counts, batch, objective

new = ['Linear','Bound','Shuffle','Uniform']
all_modes = ['R4','Drop','Total'] + new


def direction(b, y, h, uniform=False):
    groups = np.unique(h)
    if uniform:
        M = (groups[:,None] == h)
        e = (M @ y) - M.sum(1) * y.mean()
    else:
        M,k,q = clinical_counts(b,y,h,'Total')
        e = k - q @ np.arange(q.shape[1])
    assert abs(e.sum())<1e-8
    d = (e/M.sum(1)) @ M
    if np.abs(d).sum() < 1e-12:
        return np.zeros_like(d)
    return d


def adjust(z,d,linear):
    q = z.double() @ d
    if linear:
        return q
    m = d.abs().sum()*.5
    # Avoid a zero denominator for one hospital or an all-positive batch.
    return 2*m*F.softplus(q/torch.where(m>0,m,1.))


def prepare(m,b,y,h,rng):
    if m=='R4':
        return None
    if m in ['Drop','Total']:
        return batch(b,y,h,m,'cuda')
    assert m in new
    if m=='Shuffle':
        h = rng.permutation(h)
    return torch.as_tensor(direction(b,y,h,m=='Uniform'),device='cuda')


def task(m,z,off,y,data):
    f = z+off
    if m in ('Drop','Total'):
        return objective(f,y,data)[0]
    loss = F.binary_cross_entropy_with_logits(f,y)
    if m=='R4':
        return loss
    return loss + adjust(z,data,m=='Linear')/len(y)
