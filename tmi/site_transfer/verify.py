"""End-to-end invariants and de-identified public table checks."""
from .train import b,P,D,np,path,history,arms,seeds
from .residual import extra
from .models import main
from .select import pd,source
from .policy import groups,simple
from pathlib import Path
import json

def verify():
    report=[]
    def check(name,v):report.append(dict(check=name,value=v))
    fit=pd.read_csv(D/'training.csv')
    assert len(fit)==1575 and not fit.duplicated(['method','outer','held','seed']).any()
    ran=fit.query("origin=='new'")
    assert ran.groupby('method').size().eq(75).all()
    assert ran.groupby('method').parameters.nunique().eq(1).all()
    assert ran.parameters.notna().all()
    check('new_fits',len(ran))
    check('new_inner',sum(ran.held!='outer'))
    check('new_outer',sum(ran.held=='outer'))
    check('historical',len(fit)-len(ran))
    sig=set()
    for r in ran.itertuples():
        with np.load(path(r.method,r.outer,r.held,r.seed)) as a:
            assert np.isfinite(a['log']).all() and a['log'].shape[0]>0
            idx=a['ids']
            assert np.array_equal(idx,np.flatnonzero(b.groups==(r.outer if r.held=='outer' else r.held)))
            assert len(np.unique(idx))==len(idx)
            sig.add(str(a['version']))
    assert len(sig)==1125
    check('unique_signatures',len(sig))
    fit[fit.origin=='new'].groupby('method').agg(n=('method','size'),parameters=('parameters','max'),
        mean_seconds=('seconds','mean'),peak_MB=('peakMB','max')).to_csv(D/'compute.csv')
    summary=pd.read_csv(D/'summary.csv').set_index('method')
    old=pd.read_csv('results/operating/summary.csv').set_index('method')
    overlap=['auc','nll','se','sp','mid_sd']
    err=(summary.loc[history,overlap]-old.loc[history,overlap]).abs().max().max()
    assert err<1e-5,err
    check('historical_max_diff',err)
    for key,candidates in [('',main),('risk_',['Prior','Shrink','Risk','Mix'])]:
        g=pd.read_csv(D/(key+'inner.csv'))
        locked=pd.read_csv(D/(key+'locked.csv'))
        assert len(locked)==5 and locked.outer.nunique()==5
        for r in locked.itertuples():
            data=g[g.outer==r.outer]
            assert (data.held!=r.outer).all()
            z=data[data.method.isin(candidates+['R4'])].groupby('method')[['auc','nll']].mean()
            eligible=z[z.auc>=z.loc['R4','auc']-.005]
            m=eligible.nll.idxmin()
            if eligible.loc['R4','nll']-eligible.loc[m,'nll']<.005:m='R4'
            assert m==r.choice
    check('source_locks',10)
    d=pd.read_csv(D/'thresholds.csv')
    assert not d.duplicated(['method','outer','seed','policy']).any()
    pair=pd.read_csv(D/'paired.csv')
    assert pair.holm.between(0,1).all() and (pair.low<=pair.high).all()
    for fam,n in dict(topology=5,transfer=24,operating=24,additional=18,residual=25,qg=4).items():
        assert sum(pair.family==fam)==n
    test=d[d.policy.isin(['Budget','Equal'])].groupby(['method','outer','policy']).source_sp.mean().unstack()
    assert (test.Budget>=test.Equal-.0200001).all()
    assert min(d[d.policy=='Worst'].worst_source_se)>=.8999999
    assert min(d[d.policy=='Equal'].source_se)>=.8999999
    check('threshold_rows',len(d))
    graph=pd.read_csv(D/'graph_intervention.csv')
    assert len(graph)==90 and graph.replay.max()<1e-5 and graph.reverse.max()<1e-5
    check('inference_replays',len(graph)//3)
    check('max_replay_error',graph.replay.max())
    check('reverse_error',graph.reverse.max())
    extra_files=list(P.glob('confirm_*.npz'))
    assert len(extra_files)==90
    for f in extra_files:
        with np.load(f) as record:
            assert np.isfinite(record['z']).all() and np.isfinite(record['grad'])
            sig.add(str(record['version']))
    assert len(sig)==1215
    check('supplementary_backbone_fits',90)
    check('all_new_fits',len(sig))
    for name,n in [('backbone_paired',18),('feature_geometry_ci',8),('calibration_pairs',24),('calibration_refit',12)]:
        rows=pd.read_csv(D/(name+'.csv'))
        assert len(rows)==n and rows.holm.between(0,1).all()
    audit=pd.read_csv(D/'refit_audit.csv')
    assert len(audit)==105 and audit.max_gradient.max()<1e-6
    check('refit_max_gradient',audit.max_gradient.max())
    for f in D.glob('*.csv'):
        v=pd.read_csv(f)
        assert not set(v.columns)&{'patient','id','ids','label','path','logit','prediction','feature','filename'}
        assert not np.isinf(v.select_dtypes('number')).any().any()
        if f.name!='training.csv':assert not v.isna().any().any(),f
    pd.DataFrame(report).to_csv(D/'checks.csv',index=False)
    print(pd.DataFrame(report).to_string(index=False))
if __name__=='__main__':verify()
