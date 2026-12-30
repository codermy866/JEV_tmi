"""Evaluate source-fitted heads with no target-dependent normalization or selection."""
from collections import defaultdict
import hashlib
import os
import time
import numpy as np
import torch as t

from .pages import P,manifest
from .clinical import features,predict
from .train import filename,rows,seeds,b,jobs,all_modes,new,root
from .audit import write
import pandas as pd


def verify_fits():
    records = []
    keys = set()
    for kind,c,h in jobs():
        tr = np.flatnonzero((b.groups!=c)&(b.groups!=h))
        va = np.setdiff1d(np.arange(len(b.y)),tr)
        for s in seeds:
            for m in new if kind=='internal' else all_modes:
                file = filename(kind,c,h,s,m)
                with np.load(file) as a:
                    np.testing.assert_array_equal(a['ids'],va)
                    assert len(a['f'])==len(va) and np.isfinite(a['f']).all()
                    assert np.isfinite(a['off']).all() and a['params']==1328258
                    assert a['train'].shape==(20*((len(tr)+63)//64),3)
                    assert np.isfinite(a['train']).all() and a['train'][:,2].max()>0
                    assert a['signature'].item() not in keys
                    keys.add(a['signature'].item())
                    if h=='external':
                        assert file.with_suffix('.pt').is_file()
                    records.append(dict(protocol=kind,held1=c,held2=h,seed=s,method=m,
                                        patients_train=len(tr),parameters=int(a['params']),
                                        seconds=float(a['seconds']),peak_MiB=float(a['peak']),
                                        peak_gradient=float(a['train'][:,2].max()),gpu=int(a['gpu'])))
    assert len(records)==len(keys)==306 and len(list(root.glob('*.npz')))==306
    write(pd.DataFrame(records),'fits')
    print('306 unique source-only fits verified',flush=True)


def source_scores():
    from count_study.select import read
    for kind in ('internal','common'):
        for m in all_modes:
            out = np.full((len(seeds),len(b.y)),np.nan)
            base = out.copy()
            for c in b.centers:
                for j,s in enumerate(seeds):
                    if kind=='internal' and m not in new:
                        idx,f,o = read(m,c,'outer',s)
                    else:
                        with np.load(filename(kind,c,'outer',s,m)) as a:
                            idx,f,o = a['ids'],a['f'],a['off']
                    np.testing.assert_array_equal(idx,np.flatnonzero(b.groups==c))
                    assert np.isnan(out[j,idx]).all()
                    out[j,idx],base[j,idx] = f,o
            assert np.isfinite(out).all() and np.isfinite(base).all()
            if m=='R4':
                reference = base
                np.save(P/(kind+'_clinical.npy'),reference)
            else:
                np.testing.assert_allclose(base,reference,atol=2e-6)
            np.save(P/(kind+'_'+m+'.npy'),out)


@t.inference_mode()
def external():
    assert (P/'audit.ok').exists()
    rec = manifest()
    # This block receives no target labels; the fields used are age, HPV, TCT.
    off = predict(features(rows),b.y,np.arange(len(b.y)),features(rec)).astype(np.float32)
    with np.load(P/'source_norm.npz') as nz:
        sd = t.tensor(nz['sd'],device='cuda').clamp_min(1e-5)
        mu = t.tensor(nz['mu'],device='cuda')
    ns = np.load(P/'subsets.npz')['n']
    by_length = defaultdict(list)
    for i,n in enumerate(ns):
        by_length[int(n)].append(i)
    heads = {}
    for m in all_modes:
        for j,s in enumerate(seeds):
            net = b.Net(5120)
            model = filename('common','all','external',s,m).with_suffix('.pt')
            net.load_state_dict(t.load(model,map_location='cpu',weights_only=True))
            heads[m,j] = net.cuda().eval()
    predictions = {m:np.full((len(seeds),len(rec)),np.nan) for m in all_modes}
    for n,indices in sorted(by_length.items()):
        for a in range(0,len(indices),32):
            idx = indices[a:a+32]
            arrays = []
            for i in idx:
                with np.load(P/'features'/f'{i}.npz') as f:
                    arrays.append(f['features'])
            x = t.tensor(np.stack(arrays),device='cuda')
            assert tuple(x.shape)==(len(idx),n,5120)
            x = ((x-mu)/sd).clamp(-6,6)[:,None]
            for (m,j),net in heads.items():
                u,v = net(x)
                w,z = b.pool(u,v)
                assert t.isfinite(z).all() and (w.sum((1,2))-1).abs().max()<1e-5
                if a==0 and n==120:
                    alt = b.pool(*net(x.reshape(len(idx),12,10,5120)))[1]
                    t.testing.assert_close(z,alt,atol=1e-5,rtol=1e-5)
                predictions[m][j,idx] = z.cpu().numpy()+off[idx]
    np.save(P/'external_clinical.npy',np.broadcast_to(off,(len(seeds),len(rec))))
    for m,arr in predictions.items():
        assert np.isfinite(arr).all() and arr.shape==(3,972)
        np.save(P/('external_'+m+'.npy'),arr)
    print(time.ctime(),'all external models scored',len(rec),flush=True)


if __name__=='__main__':
    import sys
    os.umask(0o077)
    t.set_num_threads(1)
    if sys.argv[1]=='source':
        verify_fits()
        source_scores()
    else:
        external()
