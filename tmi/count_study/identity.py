"""Descriptive math audit using only archived source out-of-hospital predictions."""
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from .objective import batch, objective
from .select import source, seeds, b, write


def test(f, off, labels, hospital, mode):
    n = len(labels)
    value = torch.as_tensor(f, dtype=torch.double).requires_grad_()
    y = torch.as_tensor(labels, dtype=torch.double)
    package = batch(off, labels, hospital, mode, 'cpu')
    mask, obs, soft, _ = package
    M = mask.double()
    target = soft @ torch.arange(n+1, dtype=torch.double)
    error = obs.double() - target
    base = bce(value, y)
    val = objective(value, y, package)[0]
    diff = torch.autograd.grad(n*(val-base), value)[0]
    group_error = (M @ diff - error).abs().max().item()
    delta = torch.linspace(-1, 1, len(M), dtype=torch.double)
    perturbed = value.detach() + delta @ M
    change = objective(perturbed, y, package)[0] - bce(perturbed, y)
    shift_error = (n*(change-(val-base).detach()) - error @ delta).abs().item()
    assert max(shift_error, group_error) < 1e-8
    if mode == 'Total':
        assert abs(diff.sum()) < 1e-8
    component = ((M @ diff)/M.sum(1)) @ M
    return dict(group_error=group_error, shift_error=shift_error,
                abs_sum_change=abs(diff.sum().item()), norm2=diff.square().sum().item(),
                common2=component.square().sum().item(),
                contrast2=(component-diff).square().sum().item())


def run():
    torch.set_num_threads(1)
    tab = []
    for c in b.centers:
        for seed in seeds:
            ids, f, off = source('R4', c, seed)
            assert (b.groups[ids]!=c).all()
            order = np.random.default_rng(seed).permutation(len(ids))
            for mode in ['Anchor','Total']:
                rows = []
                for j in range(0,len(order),64):
                    k = order[j:j+64]
                    rows.append(test(f[k], off[k], b.y[ids[k]], b.groups[ids[k]], mode))
                d = pd.DataFrame(rows)
                assert abs(d.norm2.sum()-d.common2.sum()-d.contrast2.sum()) < 1e-8
                tab.append(dict(excluded=c, seed=seed, method=mode, batches=len(d),
                                max_group_error=d.group_error.max(), max_shift_error=d.shift_error.max(),
                                max_abs_sum_change=d.abs_sum_change.max(),common2=d.common2.sum(),
                                contrast2=d.contrast2.sum(),total2=d.norm2.sum()))
    t = pd.DataFrame(tab)
    write(t, 'identity')
    for m, g in t.groupby('method'):
        print(m, g.batches.sum(), g.common2.sum()/g.total2.sum(),
              g.max_group_error.max(), g.max_shift_error.max(), g.max_abs_sum_change.max())


if __name__ == '__main__':
    run()
