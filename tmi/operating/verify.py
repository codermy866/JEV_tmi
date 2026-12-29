"""Final cross-table and cache integrity checks. Write aggregate checks only."""
from .eval import b,np,pd,Path,D,P,base,arms,seeds
from .cross import root,backbones,methods
import json
def verify():
    notes=[]
    def check(key,value):
        notes.append(dict(check=key,value=value))
    assert len(b.y)==984 and sum(b.y)==303
    counts=pd.DataFrame([dict(center=c,total=(b.groups==c).sum(),positive=b.y[b.groups==c].sum(),
                               negative=(1-b.y[b.groups==c]).sum()) for c in b.centers])
    counts.to_csv(D/'cohort.csv',index=False)
    check('cohort',len(b.y))
    logs=pd.read_csv(D/'manifest.csv')
    assert len(logs)==975 and logs.groupby('method').size().eq(75).all()
    sig=set()
    for f in P.glob('*_*_[0-9]*_*.npz'):
        with np.load(f) as a:
            sig.add(str(a['signature']))
    assert len(sig)==975
    check('unique_primary_signatures',len(sig))
    cross=[]
    for f in sorted(root.glob('*.npz')):
        tag,c,h,s,m=f.stem.split('_')
        with np.load(f) as a:
            sig.add(str(a['version']))
            cross.append(dict(tag=tag,center=c,held=h,seed=s,method=m,seconds=float(a['seconds']),
                              peakMB=float(a['peak']),grad=float(a['grad'])))
    assert len(sig)==1650 and len(cross)==675
    pd.DataFrame(cross).to_csv(D/'backbone_manifest.csv',index=False)
    check('unique_all_signatures',len(sig))
    check('outer_fits',int(logs.held.eq('outer').sum()+sum(row['held']=='outer' for row in cross)))
    check('inner_fits',int(logs.held.ne('outer').sum()+sum(row['held']!='outer' for row in cross)))
    cal=pd.read_csv(D/'calibration.csv')
    polys=pd.read_csv(D/'thresholds.csv')
    key=['method','center','seed']
    assert not polys.duplicated(key+['policy']).any() and len(polys)==975
    x=polys.query("policy=='S90'").set_index(key)
    a=cal.query("policy=='Platt'").set_index(key)
    assert (x.source_se>=.9).all() and (a.coef1>0).all()
    np.testing.assert_allclose(x[['se','sp']].sort_index(),a[['se','sp']].sort_index())
    check('source_only_90_folds',len(x))
    ci=pd.read_csv(D/'threshold_ci.csv').set_index(key)
    np.testing.assert_allclose(ci.cut,x.loc[ci.index].cut)
    rem=pd.read_csv(D/'remask.csv')
    assert len(rem)==120 and rem.replay.max()<1e-5
    check('mask_replay_fits',len(rem[['center','seed']].drop_duplicates()))
    check('max_mask_replay_error',rem.replay.max())
    check('max_primary_replay_error',logs.max_replay_error.max())
    crosslog=pd.read_csv(D/'backbones.csv')
    assert len(crosslog)==9 and crosslog.replay.notna().sum()==6
    check('max_cross_replay_error',crosslog.replay.max())
    geom=pd.read_csv(D/'geometry.csv')
    assert len(geom)==175
    check('frame_contrast_error',geom.query("method!='Frame'").difference.max())
    assert geom.query("method!='Frame'").difference.max()<1e-5
    assert geom.idempotence.max()<1e-8
    expected={'paired':12+5+22+24+25,'high_sensitivity_paired':10,'threshold_uncertainty':12,'backbone_paired':24,'cross_threshold_uncertainty':12,'exploratory_probability':18}
    for name,n in expected.items():
        a=pd.read_csv(D/(name+'.csv'))
        assert len(a)==n and a.holm.between(0,1).all() and (a.low<=a.high).all(),(name,len(a))
    for file in D.glob('*.csv'):
        if file.name=='checks.csv':continue
        a=pd.read_csv(file)
        assert not {'id','ids','patient','patient_id','prediction','label','path','feature'}.intersection(a.columns)
        assert not np.isinf(a.select_dtypes(include='number').to_numpy()).any()
        if file.name!='backbones.csv':assert not a.isna().any().any(),file
    pd.DataFrame(notes).to_csv(D/'checks.csv',index=False)
    print(pd.DataFrame(notes).to_string(index=False))
if __name__=='__main__':verify()
