"""One frozen fit per source set. Run via python -m count_study.train."""
import hashlib
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

import structured_base as base
from site_transfer.train import path, seeds
from .objective import batch, objective

modes = ['Total', 'Anchor', 'Drop', 'ShuffleT', 'ShuffleA', 'Weight']
previous = ['R4', 'Prior', 'Risk']
root = Path('private/count_v1')
out = Path('results/count_v1')


def folds(stage):
    cs = list(base.centers)
    if stage == 'inner':
        return list(combinations(cs, 2))
    assert stage == 'outer'
    return [(c, 'outer') for c in cs]


def archive(m, c, h, s):
    pair = [c, h] if h == 'outer' else sorted([c, h])
    return root / ('_'.join([*pair, str(s), m]) + '.npz')


def digest():
    files = ['count_study/train.py', 'count_study/objective.py', 'structured_base.py',
             'study.py', 'jev_interval.py', 'private/logs/hash', 'count_study/PLAN.md']
    key = hashlib.sha256(b''.join(Path(f).read_bytes() for f in files))
    for f in ['private_colpo.npy', 'private/projectedA.npy']:
        with open(f, 'rb') as r:
            for block in iter(lambda: r.read(8 << 20), b''):
                key.update(block)
    key.update(base.y.tobytes())
    return key.digest()


def history_check(c, h, tr, va, off):
    targets = [c] if h == 'outer' else [c, h]
    assert np.array_equal(va, np.flatnonzero(np.isin(base.groups, targets)))
    assert np.array_equal(tr, np.flatnonzero(~np.isin(base.groups, targets)))
    for m in previous:
        for s in seeds:
            paths = [path(m, c, h, s)]
            if h != 'outer':
                paths.append(path(m, h, c, s))
            seen = []
            log = None
            for filename in paths:
                with np.load(filename) as r:
                    i = r['ids']
                    np.testing.assert_allclose(off[i], r['off'], atol=2e-6)
                    if log is not None:
                        np.testing.assert_array_equal(log, r['log'])
                    log = r['log']
                    seen.extend(i)
            np.testing.assert_array_equal(np.sort(seen), va)


def weights(tr):
    y, g = base.y[tr], base.groups[tr]
    w = np.zeros(len(base.y))
    for h in np.unique(g):
        for k in (0, 1):
            a = (g == h) & (y == k)
            assert a.any()
            w[tr[a]] = np.mean(y == k) / np.mean(y[g == h] == k)
    assert abs(w[tr].mean() - 1) < 1e-9
    return torch.tensor(w, device='cuda', dtype=torch.float32)


def fit(m, c, h, s, tr, va, x, off, y, key, smoke=False):
    dst = archive(m, c, h, s)
    oc = off.cpu().numpy()
    signature = hashlib.sha256(key + dst.name.encode() + oc.tobytes() + tr.tobytes()).hexdigest()
    if dst.exists() and not smoke:
        with np.load(dst) as r:
            assert r['signature'].item() == signature
            np.testing.assert_array_equal(r['ids'], va)
            assert np.isfinite(r['f']).all() and np.isfinite(r['log']).all()
        return
    torch.manual_seed(s)
    rng = np.random.default_rng(s)
    shuffle = np.random.default_rng(7001 + s)
    net = base.Net(5120).cuda()
    optim = torch.optim.AdamW(net.parameters(), lr=.00012, weight_decay=.02, fused=True)
    ipw = weights(tr) if m == 'Weight' else None
    log = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for epoch in range(1 if smoke else 20):
        order = rng.permutation(tr)
        for j in range(0, len(tr), 64):
            i = order[j:j+64]
            a, v = net(x[i])
            w, z = base.pool(a, v)
            f = z + off[i]
            if m in ('Weight', 'Replay'):
                loss = bce(f, y[i], weight=None if ipw is None else ipw[i])
                cond, count = loss, loss * 0
            else:
                g = base.groups[i]
                if m.startswith('Shuffle'):
                    g = shuffle.permutation(g)
                data = batch(oc[i], base.y[i], g, m, f.device)
                loss, cond, count = objective(f, y[i], data)
            reg = base.penalty(w, v, z, 'fullvar', None, None)
            optim.zero_grad(set_to_none=True)
            (loss + reg).backward()
            grad = torch.stack([p.grad.norm() for p in net.parameters()]).norm()
            optim.step()
            log.append(torch.stack([u.detach() for u in (loss, cond, count, reg, grad)]))
            if smoke:
                break
    net.eval()
    with torch.no_grad():
        a, v = net(x[va])
        w, z = base.pool(a, v)
        val = (z + off[va]).cpu().numpy()
        # A common value shift has no effect on the centered derivative.
        d = w * (v - z[:, None, None])
        _, z1 = base.pool(a, v + 1)
        err = (d - w * (v + 1 - z1[:, None, None])).abs().max().item()
        assert err < 1e-5 and (z1 - z - 1).abs().max() < 1e-5
    log = torch.stack(log).cpu().numpy()
    assert np.isfinite(val).all() and np.isfinite(log).all() and log[:, -1].max() > 0
    assert log[:, 1].min() > -1e-6 and log[:, 2].min() > -1e-6
    elapsed = time.time() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(time.strftime('%F %T'), 'smoke' if smoke else 'fit', dst.stem,
          'seconds', round(elapsed, 2), 'peakMB', round(peak), flush=True)
    if smoke:
        return
    if m == 'Replay':
        for c0, h0 in ((c, h), (h, c)):
            with np.load(path('R4', c0, h0, s)) as r:
                np.testing.assert_allclose(val[np.searchsorted(va, r['ids'])], r['f'], atol=2e-5)
        return
    tmp = dst.with_suffix('.tmp.npz')
    np.savez(tmp, ids=va, off=oc[va], f=val, w=w.cpu().numpy(), v=v.cpu().numpy(),
             signature=signature, log=log, elapsed=elapsed, err=err, peak=peak,
             gpu=os.environ['CUDA_VISIBLE_DEVICES'], ntrain=len(tr),
             params=sum(p.numel() for p in net.parameters()))
    tmp.replace(dst)


def run(stage, worker):
    root.mkdir(exist_ok=True, mode=0o700)
    assert stage in ('inner', 'outer') and worker in (0, 1)
    if stage == 'outer':
        assert (root / 'lock').read_text() == hashlib.sha256((out / 'locked.csv').read_bytes()).hexdigest()
    torch.set_num_threads(1)
    print(time.ctime(), torch.cuda.get_device_name(), 'physical index', os.environ['CUDA_VISIBLE_DEVICES'])
    assert len(base.y) == 984 and base.y.sum() == 303
    while torch.cuda.mem_get_info()[0] < 10 * 2**30:
        time.sleep(15)
    key = digest()
    X = torch.tensor(np.load('private/projectedA.npy'), device='cuda', dtype=torch.float32)
    assert X.shape == (984, 12, 10, 5120) and torch.isfinite(X).all()
    y = torch.as_tensor(base.y, device='cuda', dtype=torch.float32)
    for j, (c, h) in enumerate(folds(stage)):
        if j % 2 != worker:
            continue
        tr, te, x, edge, off, *rest = base.split(X, c, h)
        va = np.setdiff1d(np.arange(len(X)), tr)
        assert np.isin(te, va).all() and len(te) > 0
        history_check(c, h, tr, va, off.cpu().numpy())
        if j < 2 and stage == 'inner':
            fit('Total', c, h, seeds[0], tr, va, x, off, y, key, True)
            fit('Replay', c, h, seeds[0], tr, va, x, off, y, key)
        for s in seeds:
            for m in modes:
                fit(m, c, h, s, tr, va, x, off, y, key)
        del x, edge, rest


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
