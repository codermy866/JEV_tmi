"""Check fold integrity, summarize source evaluations and freeze fallback choices."""
from functools import lru_cache
import hashlib
from itertools import combinations
import time

import numpy as np
import pandas as pd
from native_stats import scalar
from site_transfer.select import load as old
from .train import archive, base as b, modes, previous, seeds, out, root, folds

methods = previous + modes


def write(table, name):
    out.mkdir(exist_ok=True, parents=True)
    p = out / (name + '.csv')
    data = table.to_csv(index=False)
    if p.exists():
        assert p.read_text() == data, name
    else:
        p.write_text(data)


@lru_cache(None)
def read(m, c, h, s):
    idx = np.flatnonzero(b.groups == (c if h == 'outer' else h))
    if m in previous:
        i, f, off, _ = old(m, c, h, s)
    else:
        with np.load(archive(m, c, h, s)) as r:
            j = np.searchsorted(r['ids'], idx)
            i = r['ids'][j]
            f, off = r['f'][j].astype(float), r['off'][j].astype(float)
            np.testing.assert_allclose(off, old('R4', c, h, s)[2], atol=2e-6)
    np.testing.assert_array_equal(i, idx)
    assert np.isfinite(f).all() and np.isfinite(off).all()
    return i, f, off


def source(m, c, s):
    rows = [read(m, c, h, s) for h in b.centers if h != c]
    ids, f, off = (np.concatenate(col) for col in zip(*rows))
    np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(b.groups != c))
    return ids, f, off


def audit(stage):
    rows = []
    signatures = set()
    for c, h in folds(stage):
        idx = np.flatnonzero((b.groups == c) | (b.groups == h))
        for s in seeds:
            for m in modes:
                with np.load(archive(m, c, h, s)) as r:
                    np.testing.assert_array_equal(idx, r['ids'])
                    assert len(idx) + r['ntrain'] == 984
                    assert r['log'].shape == (20 * ((984 - len(idx) + 63) // 64), 5)
                    assert np.isfinite(r['log']).all() and np.isfinite(r['f']).all()
                    w, v = r['w'].astype(float), r['v'].astype(float)
                    assert w.shape == v.shape == (len(idx), 12, 10)
                    assert (w > 0).all()
                    np.testing.assert_allclose(w.sum((1, 2)), 1, atol=1e-6)
                    np.testing.assert_allclose((w*v).sum((1, 2))+r['off'], r['f'], atol=1e-5)
                    assert r['err'] < 1e-5 and r['params'] == 1328258
                    assert r['signature'].item() not in signatures
                    signatures.add(r['signature'].item())
                    rows.append(dict(held_a=c, held_b=h, seed=s, method=m, stage=stage,
                                     **{k:r[k].item() for k in ['ntrain','params','gpu','peak','elapsed','err']},
                                     grad_max=r['log'][:, -1].max()))
    assert len(rows) == (180 if stage == 'inner' else 90)
    write(pd.DataFrame(rows), stage + '_fits')


def select():
    audit('inner')
    details, locks = [], []
    for c in b.centers:
        for m in methods:
            for s in seeds:
                i, f, off = source(m, c, s)
                for h in b.centers:
                    if h == c:
                        continue
                    k = b.groups[i] == h
                    details.append(dict(outer=c, held=h, seed=s, method=m,
                                        **scalar(b.y[i[k]], f[k])))
        g = pd.DataFrame([r for r in details if r['outer']==c]).groupby('method')[['auc','nll']].mean()
        limit = g.loc[previous, 'nll'].min() - .005
        floor = g.loc['R4','auc'] - .005
        use = g.loc['Total','auc'] >= floor and g.loc['Total','nll'] <= limit
        locks.append(dict(outer=c, choice='Total' if use else 'R4', auc_floor=floor, nll_limit=limit,
                          total_auc=g.loc['Total','auc'], total_nll=g.loc['Total','nll']))
    assert len(details) == 5*4*3*len(methods)
    write(pd.DataFrame(details), 'inner')
    write(pd.DataFrame(locks), 'locked')
    (root / 'lock').write_text(hashlib.sha256((out / 'locked.csv').read_bytes()).hexdigest())
    print(time.ctime(), pd.DataFrame(locks).to_string(index=False), flush=True)


if __name__ == '__main__':
    select()
