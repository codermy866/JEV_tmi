"""Post hoc center influence and midpoint variance accounting. No model selection."""
import numpy as np
import pandas as pd
from .select import out, methods, seeds, b, read, write


def run():
    centers = pd.read_csv(out/'centers.csv').set_index(['method','center'])
    rows = []
    for ref in ['R4','Risk','Prior','Drop','Anchor','ShuffleT','RiskPlatt','R4Platt']:
        m = 'TotalPlatt' if ref.endswith('Platt') else 'Total'
        d = centers.loc[m, 'nll'] - centers.loc[ref, 'nll']
        assert len(d) == 5
        for c,val in d.items():
            rows.append(dict(method=m, ref=ref, center=c, center_diff=val,
                             other_four=(d.sum()-val)/4, all_five=d.mean()))
    write(pd.DataFrame(rows),'center_influence')
    # Compare OCT and clinical covariance on five distinct outer predictors.
    # This identity describes scores, not a causal action on clinical inputs.
    accounting = []
    for m in methods:
        for s in seeds:
            loc = []
            for h in b.centers:
                i,f,o = read(m,h,'outer',s)
                y = b.y[i]
                loc.append([.5*(a[y==1].mean()+a[y==0].mean()) for a in (f,f-o,o)])
            f,z,o = np.asarray(loc).T
            cross = 2*np.mean((z-z.mean())*(o-o.mean()))
            assert abs(f.var()-z.var()-o.var()-cross) < 1e-10
            accounting.append(dict(method=m,seed=s,full_var=f.var(),oct_var=z.var(),
                                   base_var=o.var(),cross_term=cross))
    frame = pd.DataFrame(accounting)
    write(frame,'outer_variance')
    print(frame.groupby('method').mean().drop(columns='seed').round(6))


if __name__ == '__main__':
    run()
