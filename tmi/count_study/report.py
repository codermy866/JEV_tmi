"""Paired stratified evaluation conditional on fixed learners and fallback decisions."""
from functools import lru_cache
import hashlib
import time

import numpy as np
import pandas as pd
from scipy.special import expit
import torch

from sampling_stats import W, interval, adjust
from operating.statistics import avg, auc, midpoint, loss
from native_stats import scalar
from .select import (read, methods, source, seeds, b, out, root, write, audit,
                     combinations)

calibrated = ['R4Platt', 'RiskPlatt', 'TotalPlatt']
labels = b.y.astype(int)


@lru_cache(None)
def weights(c):
    src = np.column_stack([W[h] for h in b.centers if h != c]).astype('int16')
    dst = W[c].astype('int16')
    return tuple(np.vstack([np.ones(a.shape[1], dtype='int16'), a]) for a in (src, dst))


def calibrate(x, y, w, f, target, out_w):
    """C=1 logistic probability scaling with an unpenalized constant in each draw."""
    def gpu(v):
        return torch.as_tensor(v, dtype=torch.float64, device='cuda')
    x, y, w, f, target, out_w = map(gpu, (x, y, w, f, target, out_w))
    slope = w.new_zeros(len(w))
    bias = slope.clone()
    for _ in range(30):
        p = (slope[:, None]*x + bias[:, None]).sigmoid()
        resid = w*(p-y)
        a = resid @ x + slope
        d = resid.sum(1)
        err = torch.maximum(a.abs(), d.abs()).max().item()
        if err < 1e-7:
            break
        v = w*p*(1-p)
        u = v @ (x*x) + 1
        t = v.sum(1)
        r = v @ x
        det = u*t-r*r
        slope -= (t*a-r*d)/det
        bias -= (u*d-r*a)/det
    assert err < 1e-7 and slope[0] > 0
    z = slope[:,None]*f+bias[:,None]
    nll = (out_w * torch.logaddexp(z * (1-2*target), z.new_zeros(()))).mean(1)
    brier = (out_w*(z.sigmoid()-target).square()).mean(1)
    return (slope.cpu().numpy(), bias.cpu().numpy(), nll.cpu().numpy(), brier.cpu().numpy(), err)


def threshold(x, y, w):
    pos = y == 1
    ix = np.argsort(x[pos])
    v = x[pos][ix]
    counts = w[:, pos][:, ix]
    cuts = v[(counts.cumsum(1, dtype=np.int16) > len(v)//10).argmax(1)]
    assert cuts[0] == np.sort(x[pos])[pos.sum()//10]
    return cuts


def measures(i, f, threshold, w):
    pos = labels[i] == 1
    se = (w[:,pos]*(f[pos] >= threshold[:,None])).sum(1)/pos.sum()
    sp = (w[:,~pos]*(f[~pos] < threshold[:,None])).sum(1)/(~pos).sum()
    return se, sp


def location(z, y):
    p, n = z[y == 1].mean(), z[y == 0].mean()
    return (p+n)/2, p-n


def same_model():
    pairs = []
    for m in methods:
        for c, h in combinations(b.centers, 2):
            for s in seeds:
                items = {}
                for first, second in [(c,h), (h,c)]:
                    i, f, off = read(m, first, second, s)
                    items[second] = np.array([location(v,labels[i]) for v in (f, f-off, off)])
                a, d = items[c], items[h]
                pairs.append(dict(method=m, first=c, second=h, seed=s,
                                  full_abs=abs(a[0,0]-d[0,0]), oct_abs=abs(a[1,0]-d[1,0]),
                                  base_abs=abs(a[2,0]-d[2,0]), gap=(a[0,1]+d[0,1])/2,
                                  oct_gap=(a[1,1]+d[1,1])/2))
    df = pd.DataFrame(pairs)
    assert len(df) == 30*len(methods)
    write(df, 'held_pairs')
    tab = df.groupby('method')[['full_abs','oct_abs','base_abs','gap','oct_gap']].mean()
    write(tab.reset_index(), 'mechanism')
    return tab


def once(name, choice, details, cuts, calibration):
    z = np.full((3,len(labels)), np.nan)
    oct_z = z.copy()
    se, sp, nl, br = [], [], [], []
    for c in b.centers:
        m = choice[c] if name == 'Fallback' else name.removesuffix('Platt')
        ws, wo = weights(c)
        within = []
        for j, s in enumerate(seeds):
            i, f, off = read(m,c,'outer',s)
            src, x, _ = source(m,c,s)
            assert np.array_equal(src, np.concatenate([np.flatnonzero(b.groups == h)
                                                      for h in b.centers if h != c]))
            assert np.isnan(z[j,i]).all() and not np.intersect1d(i,src).size
            y = labels[src]
            t = threshold(x,y,ws)
            a, d = measures(i,f,t,wo)
            oct_z[j,i] = f-off
            if name in calibrated:
                slope, bias, nll, brier, err = calibrate(x,y,ws,f,labels[i],wo)
                # Source scaling is increasing in every draw. Transform the
                # decision threshold along with the scores, without rounding ties.
                assert (slope>0).all()
                nl.append(nll)
                br.append(brier)
                calibration.append(dict(method=name,center=c,seed=s,slope=slope[0],
                                        intercept=bias[0],max_grad=err,min_slope=slope.min()))
                f = slope[0]*f+bias[0]
                t = slope*t+bias
                x = slope[0]*x+bias[0]
            z[j,i] = f
            within.append([a,d])
            l, gap = location(f, labels[i])
            record = scalar(labels[i],f)
            details.append(dict(method=name, center=c, seed=s, **record, se=a[0], sp=d[0],
                                mid=l, gap=gap, raw_oct_sd=oct_z[j,i].std()))
            cuts.append(dict(method=name, center=c, seed=s, cut=t[0],
                             lower=np.quantile(t[1:],.025),upper=np.quantile(t[1:],.975),
                             source_se=np.mean(x[y==1]>=t[0]),se=a[0],sp=d[0]))
        u,v = np.mean(within,axis=0)
        se.append(u)
        sp.append(v)
    assert np.isfinite(z).all() and np.isfinite(oct_z).all()
    def split(a):
        return a[0], a[1:]
    scores = dict(auc=auc(z), nll=avg(loss(z)), brier=avg((expit(z)-labels)**2),
                  se=split(np.mean(se,0)), sp=split(np.mean(sp,0)), worst_se=split(np.min(se,0)))
    if name not in calibrated:
        scores.update(mid_sd=midpoint(z),oct_mid_sd=midpoint(oct_z))
    else:
        for k, arr in [('nll',nl),('brier',br)]:
            value = split(np.mean(arr, 0))
            assert np.isclose(value[0],scores[k][0])
            scores[k] = value
    return scores


def run():
    torch.set_num_threads(1)
    assert (root / 'lock').read_text() == hashlib.sha256((out / 'locked.csv').read_bytes()).hexdigest()
    audit('inner')
    audit('outer')
    choice = pd.read_csv(out/'locked.csv').set_index('outer').choice.to_dict()
    same_model()
    details, cuts, calibration, stats, ci = [], [], [], {}, []
    for name in methods + ['Fallback'] + calibrated:
        stats[name] = once(name,choice,details,cuts,calibration)
        for metric, (point, draws) in stats[name].items():
            assert len(draws)==10000 and np.isfinite(draws).all()
            ci.append(dict(method=name,metric=metric,value=point,
                           low=np.quantile(draws,.025),high=np.quantile(draws,.975)))
        print(time.strftime('%T'),name,flush=True)
    df = pd.DataFrame(details)
    assert not df.duplicated(['method','center','seed']).any()
    assert len(df) == len(stats)*15
    grouped = df.groupby(['method','center']).mean().drop(columns='seed')
    summary = grouped.groupby(level=0).mean()
    for k in ['auc','se','sp']:
        summary['worst_'+k] = grouped.groupby(level=0)[k].min()
    for m, values in stats.items():
        for k, (v, draws) in values.items():
            if k in summary:
                assert abs(summary.loc[m,k]-v)<1e-9
    historical = pd.read_csv('results/site_transfer/summary.csv').set_index('method')
    for m in ('R4','Prior','Risk'):
        for k in ('auc','nll','se','sp'):
            assert abs(summary.loc[m,k]-historical.loc[m,k]) < 1e-7
    write(pd.DataFrame(cuts),'thresholds')
    write(pd.DataFrame(calibration),'calibration')
    write(df,'detail')
    write(grouped.reset_index(),'centers')
    write(summary.reset_index(),'summary')
    write(pd.DataFrame(ci),'ci')
    pairs = []
    def add(family,ref,k,m='Total'):
        u,x = stats[m][k]
        v,y = stats[ref][k]
        pairs.append(dict(family=family,method=m,ref=ref,metric=k,diff=u-v,**interval(x-y)))
    for ref in ['R4','Prior','Risk','R4Platt','Weight']:
        add('efficacy',ref,'nll')
    for ref in ['ShuffleT','Drop','Anchor']:
        add('mechanism',ref,'nll')
    add('mechanism','ShuffleT','mid_sd')
    for k in ['se','sp','worst_se']:
        add('transfer','R4',k)
    for m in ['Total','Anchor','Drop','ShuffleA','ShuffleT','Weight','Fallback']:
        add('descriptive','R4','auc',m)
    for m,ref in [('Anchor','ShuffleA'), ('TotalPlatt','RiskPlatt'), ('TotalPlatt','R4Platt')]:
        add('descriptive',ref,'nll',m)
    frame = pd.DataFrame(pairs)
    final = pd.concat([adjust(g) for _,g in frame.groupby('family')],ignore_index=True)
    write(final,'paired')
    print(summary[['auc','nll','se','sp','worst_se']].round(5))
    print('complete',time.ctime())


if __name__ == '__main__':
    run()
