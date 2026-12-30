"""Post hoc diagnostics of scale as an alternative to true hospital alignment."""
from itertools import combinations
import pandas as pd
import numpy as np
from .select import b, seeds, read, methods, write


def statistics(pair):
    # Equal weight for each hospital and each label. No threshold is selected.
    loc, gap, variance = [], [], []
    for f, y in pair:
        n,p = [f[y==k] for k in (0,1)]
        loc.append((p.mean()+n.mean())/2)
        gap.append(p.mean()-n.mean())
        variance.extend([n.var(),p.var()])
    scale = np.sqrt(np.mean(variance))
    assert scale > 0
    shift = abs(loc[0]-loc[1])
    return np.array([shift, np.mean(gap), scale, shift/scale, np.mean(gap)/scale])


def run():
    rows = []
    for m in methods:
        for c,h in combinations(b.centers,2):
            for s in seeds:
                data = [read(m,u,v,s) for u,v in [(c,h),(h,c)]]
                for kind in ['full','oct']:
                    pair = [(f if kind=='full' else f-off, b.y[i]) for i,f,off in data]
                    p = statistics(pair)
                    q = statistics([(x*.31+2.7,y) for x,y in pair])
                    np.testing.assert_allclose(q[-2:],p[-2:],rtol=1e-10,atol=1e-10)
                    rows.append(dict(method=m,first=c,second=h,seed=s,stage=kind,mid_abs=p[0],
                                     gap=p[1],within_sd=p[2],norm_abs=p[3],norm_gap=p[4]))
    d = pd.DataFrame(rows)
    g = d.groupby(['stage','method'])[['mid_abs','gap','within_sd','norm_abs','norm_gap']].mean()
    for kind in ['full','oct']:
        a = g.loc[kind]
        # One diagnostic global rescaling, matching mean label separation.
        g.loc[kind,'gap_matched_abs'] = (a.mid_abs*a.loc['Total','gap']/a.gap).values
    write(g.reset_index(), 'scale_audit')
    squares = pd.read_csv('results/count_v1/held_pairs.csv').set_index('method')
    t = squares[['full_abs','oct_abs','base_abs']].pow(2).groupby('method').mean()
    t.columns = ['full_ms','oct_ms','base_ms']
    t['cross_term'] = t.full_ms - t.oct_ms - t.base_ms
    write(t.reset_index(), 'location_decomposition')
    print(g.round(4))
    t = d[d.stage=='full'].groupby(['first','second','method']).norm_abs.mean().unstack()
    print('Smaller normalized difference, of ten correlated pairs')
    print(t.gt(t.Total,axis='index').sum())


if __name__ == '__main__':
    run()
