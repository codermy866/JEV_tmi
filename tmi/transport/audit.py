"""Pixel-hash, page and registry checks without exporting private fields."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from .pages import P,D,manifest,dataset


def write(table,name):
    assert not table.isna().any().any() and np.isfinite(table.select_dtypes('number')).all().all()
    D.mkdir(exist_ok=True,parents=True)
    dst = D/(name+'.csv')
    raw = table.to_csv(index=False)
    if dst.exists():
        assert dst.read_text()==raw
    else:
        dst.write_text(raw)


def source():
    src = Path(os.environ['JEV_PHYSICAL_CACHE']).parent/'pixels'
    directory = P/'hash'
    directory.mkdir(exist_ok=True)
    for j in range(984):
        out = directory/(str(j)+'.npy')
        item = src/f'{j}.npz'
        if out.exists() and out.stat().st_mtime >= item.stat().st_mtime:
            continue
        with np.load(item) as f:
            x = f['x']
            assert x.shape==(120,224,224,3) and x.dtype==np.uint8
            values = [sha256(page.tobytes()).hexdigest() for page in x]
        np.save(directory/f'{j}.tmp.npy',values)
        (directory/f'{j}.tmp.npy').replace(out)
        if j%100==0:
            print(time.ctime(),j,flush=True)
    (P/'hash.ok').touch()


def cohort():
    lock = json.loads((dataset/'197_rime_jev_20261012/INPUT_LOCK.json').read_text())
    raw = Path(lock['cohort_path']).read_bytes()
    assert sha256(raw).hexdigest()==lock['cohort_sha256']
    src = json.loads(raw)
    rows = manifest()
    assert len({r['case_id'] for r in rows})==len(rows)
    assert not {str(r['case_id']) for r in rows}.intersection(str(r['case_id']) for r in src)
    assert not {str(r['patient_key']) for r in rows}.intersection(str(r['key']) for r in src)
    frame = pd.read_csv(dataset/'15_postlock_external'/'external_cohort_manifest.csv',
                        dtype={'patient_key':str,'case_id':str}).set_index('patient_key')
    assert len(frame)==len(rows) and frame.index.is_unique
    for r in rows:
        k = frame.loc[str(r['patient_key'])]
        assert str(r['case_id'])==str(k.case_id) and r['center']==k.center and int(k.y)==int(r['y'])
        assert len(r['oct_images'])==sum(r['site_valid_mask'])==int(k.oct_sites_available)
    return rows,lock['bundle_revision']


def audit():
    rows,revision = cohort()
    assert (P/'hash.ok').exists() and (P/'pixels.ok').exists()
    ref = np.concatenate([np.load(P/'hash'/f'{i}.npy') for i in range(984)])
    assert len(ref)==984*120
    src = set(ref)
    seen = {}
    records = []
    for i,r in enumerate(rows):
        with np.load(P/'pixels'/f'{i}.npz') as x,np.load(P/'features'/f'{i}.npz') as z:
            sig = sha256(json.dumps([r['patient_key'],r['oct_images']],sort_keys=True).encode()).hexdigest()
            assert x['signature'].item()==z['signature'].item()==sig
            assert sha256(x['hash'].tobytes()).hexdigest()==z['digest'].item()
            assert z['revision'].item()==revision
            assert np.array_equal(x['site'],z['site']) and np.array_equal(x['page'],z['page'])
            valid = np.bincount(x['site'],minlength=12)
            for j,k in enumerate(valid):
                assert np.array_equal(x['page'][x['site']==j],np.arange(k))
            n = len(x['hash'])
            assert z['features'].shape==(n,5120) and n>0 and np.isfinite(z['features']).all()
            shared,collision = 0,0
            for digest in x['hash']:
                shared += int(digest in src)
                collision += int(seen.setdefault(digest,i)!=i)
            records.append(dict(center=r['center'],patients=1,positive=int(r['y']),
                                sites=len(r['oct_images']),pages=n,complete12=int(all(valid>0)),
                                full120=int(all(valid==10)),full60=int(all(valid==5)),
                                five_stacks=int(sum(valid==5)),ten_stacks=int(sum(valid==10)),
                                other_stacks=int(sum((valid>0)&(valid!=5)&(valid!=10))),
                                errors=int(x['errors'].sum()),warnings=int(x['warnings'].sum()),
                                shared_source_crops=shared,shared_target_crops=collision,
                                within_repeats=n-len(set(x['hash']))))
    df = pd.DataFrame(records)
    t = df.groupby('center').sum().reset_index()
    write(t,'acquisition')
    print(t.to_string(index=False))
    # All records are retained. Explicitly mark any overlap, even a blank crop.
    np.savez(P/'subsets.npz',full120=df.full120.values.astype(bool),full60=df.full60.values.astype(bool),
             n=df.pages.values,complete12=df.complete12.values.astype(bool))
    (P/'audit.ok').touch()


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='source':
        source()
    elif sys.argv[1]=='registry':
        print(len(cohort()[0]),'matched across both registries and disjoint from source')
    else:
        audit()
