"""Read back aggregate reports and check the precommitted gates."""
import numpy as np
import pandas as pd
from .pages import D
from .audit import write
from .loss import all_modes


def csv(name):
    t = pd.read_csv(D/(name+'.csv'))
    assert not t.isna().any().any() and np.isfinite(t.select_dtypes('number')).all().all()
    return t


def gate(protocol):
    c=csv(protocol+'_centers').set_index(['method','center'])
    p=csv(protocol+'_paired').set_index(['ref','metric'])
    t=csv(protocol+'_summary').set_index('method')
    assert set(c.index.get_level_values(0))==set(all_modes+['clinical'])
    details=csv(protocol+'_detail')
    n=5 if protocol=='internal' else 3
    assert len(details)==n*3*len(t) and set(details.seed)=={17,29,43}
    assert not details.duplicated(['method','center','seed']).any()
    assert len(p)==35
    for name in ['se','sp','brier','auc','nll','ap']:
        np.testing.assert_allclose(details.groupby('method')[name].mean().sort_index(),
                                   t[name].sort_index(), atol=1e-8)
        for r in all_modes+['clinical']:
            if r!='Bound' and name!='ap':
                assert abs(t.loc['Bound',name]-t.loc[r,name]-p.loc[(r,name),'diff'])<1e-8
    checks=[]
    def check(key,v,bound,op):
        ok={'lt':v<bound,'gt':v>bound,'ge':v>=bound}[op]
        checks.append(dict(protocol=protocol,gate=key,value=v,op=op,bound=bound,passed=bool(ok)))
    check('auc_lower_vs_R4',p.loc[('R4','auc'),'low'],-.005,'gt')
    check('nll_vs_R4',p.loc[('R4','nll'),'diff'],0,'lt')
    check('nll_vs_R4_holm',p.loc[('R4','nll'),'holm'],.05,'lt')
    if protocol=='internal':
        check('nll_upper_vs_Total',p.loc[('Total','nll'),'high'],.005,'lt')
        for m in ['Shuffle','Linear','Uniform']:
            check('nll_vs_'+m,p.loc[(m,'nll'),'diff'],0,'lt')
            check('nll_vs_'+m+'_holm',p.loc[(m,'nll'),'holm'],.05,'lt')
    else:
        a=csv('acquisition')
        assert a.patients.sum()==972 and a.sites.sum()==10776
        assert a.complete12.sum()==859
        cuts=csv('external_thresholds')
        assert cuts.groupby(['method','seed']).cut.nunique().max()==1
    for name in ['se','sp']:
        delta=c.loc['Bound',name]-c.loc['R4',name]
        check('minimum_'+name+'_change',delta.min(),-.02,'ge')
    print(pd.DataFrame(checks).to_string(index=False))
    return checks


def main():
    fits=csv('fits')
    assert len(fits)==306 and fits.parameters.eq(1328258).all()
    assert not fits.duplicated(['method','protocol','held1','held2','seed']).any()
    assert len(fits.query("protocol=='internal'"))==180
    assert len(fits.query("protocol=='common' and held1=='all'"))==21
    assert set(fits.gpu)=={0,1}
    compute=fits.groupby(['protocol','method']).agg(fits=('seed','size'),mean_s=('seconds','mean'),
            max_MiB=('peak_MiB','max'),max_grad=('peak_gradient','max')).reset_index()
    write(compute,'compute')
    write(pd.DataFrame(gate('internal')+gate('external')),'gates')
    for protocol in ['internal','external']:
        df=csv(protocol+'_stress')
        score=csv(protocol+'_detail')
        cols=['method','center','seed']
        z=df.merge(score,on=cols,validate='1:1')
        assert (z.worst_nll+1e-8>=z.nll).all()
        assert (z.se_neg<=z.se+1e-8).all() and (z.se_pos>=z.se-1e-8).all()
        assert (z.sp_pos<=z.sp+1e-8).all() and (z.sp_neg>=z.sp-1e-8).all()
    allowed = {'method','center','family','ref','metric','held1','held2','protocol','subset',
               'op','gate','state','status'}
    for path in D.glob('*.csv'):
        frame=csv(path.stem)
        assert not set(frame.columns)&{'id','ids','age','hpv','tct','patient','label','filename','path',
                                       'logit','probability','prediction','patient_key','case_id','key'}
        for name,col in frame.select_dtypes(exclude=['number','bool']).items():
            assert name in allowed and col.str.fullmatch('[A-Za-z0-9_]+').all(),(path,name)
    print('public tables verified')


if __name__=='__main__':
    main()
