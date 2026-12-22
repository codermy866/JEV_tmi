"""Read-only integrity audit. Run with the same environment as run_site_budget.sh."""
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import structured_base as base
import study
import site_budget as s


def inputs():
    meta = json.loads((base.BASE.parent/'FEATURE_MANIFEST.json').read_text())
    for name,key in [('frame_hidden.npy','packed'),('frame_mask.npy','mask'),('PACKED_FRAME_INDEX.json','index')]:
        digest=hashlib.sha256()
        with (base.BASE/name).open('rb') as f:
            for chunk in iter(lambda:f.read(2**24),b''):
                digest.update(chunk)
        assert digest.hexdigest()==meta[key+'_sha256']
    assert len(set(study.keys))==len(base.y)==984 and base.y.sum()==303
    assert np.load(base.BASE/'frame_mask.npy').all()
    x=np.load(base.BASE/'frame_hidden.npy',mmap_mode='r')
    assert x.shape==(984,12,10,5120)
    assert all(np.isfinite(x[j:j+16]).all() for j in range(0,len(x),16))
    assert np.isfinite(np.load('private_colpo.npy')).all()
    print('PASS hashes, finite features and unique keys')


def verify():
    expected=set()
    for c in base.centers:
        plan=json.loads((s.ROOT/f'{c}.json').read_text())
        assert plan['outer']==list(s.MODELS) and len(plan['alpha'])==30
        held=[h for h in base.centers if h!=c]
        for h in held+['outer']:
            tr,te,cov,_=base.inputs(c,h)
            assert not np.intersect1d(tr,te).size and not (base.groups[tr]==c).any()
            assert len(np.unique(te))==len(te)>0
            b=base.fit_lr(cov,tr,te).astype('float32')
            for seed in s.SEEDS:
                for m in s.MODELS:
                    name=f'{c}_{h}_{seed}_{m}.npz'
                    expected.add(name)
                    y,prior,r=s.read(base,c,h,seed,m)
                    np.testing.assert_allclose(prior,b,rtol=1e-6,atol=1e-6)
                    assert r.shape==(43,len(te)) and np.isfinite(r).all() and r[0].std()>0
        for seed in s.SEEDS:
            ref=np.array([s.read(base,c,h,seed,'fullvar')[2][0].std() for h in held])
            for m in s.MODELS:
                folds=[s.read(base,c,h,seed,m) for h in held]
                sd=np.array([r[0].std() for _,_,r in folds])
                target=[1,s.optimize(folds,False),s.optimize(folds,True),sd@ref/max(sd@sd,1e-12)]
                np.testing.assert_allclose(plan['alpha'][f'{m}_{seed}'],target)
        print('PASS',c,flush=True)
    assert len(expected)==750 and expected=={p.name for p in s.ROOT.glob('*.npz')}
    for name,n,cols in [('detail',615,['method','center','seed']),('centers',205,['method','center']),
                        ('summary',41,['method']),('paired',12,['method','ref','metric'])]:
        df=pd.read_csv(s.OUT/f'{name}.csv')
        assert len(df)==n and not df.duplicated(cols).any()
        for k,v in df.select_dtypes('number').items():
            if k.endswith('_relative'):
                assert (v.isna()==(df.oct_sd<=1e-8)).all()
                v=v.dropna()
            assert np.isfinite(v).all()
    np.testing.assert_allclose(df.holm,np.minimum(1,np.maximum.accumulate(df.p.values*np.arange(12,0,-1))))
    print('PASS 750 fits, 150 inner-only plans, reports and Holm')


if __name__=='__main__':
    inputs()
    if '--inputs' not in sys.argv:
        verify()
