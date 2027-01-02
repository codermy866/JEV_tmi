"""Reconcile the first ten TIFF pages against frozen PNG inputs without labels."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import time
import warnings

import numpy as np
from PIL import Image
from study import rows, groups
from transport.pages import P as OLD, crop

P = Path('private/reference_v1')


def inventory():
    files = defaultdict(list)
    for f in Path(os.environ['JEV_TIFF_ROOT']).rglob('*'):
        if f.suffix.lower() in ('.tif','.tiff'):
            files[f.stem].append(f)
    seen = set()
    for i,r in enumerate(rows):
        stacks = []
        for j in range(12):
            seq = r['oct_sites'][str(j+1)]
            assert len(seq)==10
            stem = Path(seq[0]).stem.rsplit('_',1)[0]
            if stem not in files:
                continue
            assert groups[i]=='xiangyang' and len(files[stem])==1 and stem not in seen
            seen.add(stem)
            stacks.append((j,files[stem][0],seq))
        if stacks:
            yield i,stacks
    assert len(seen)==1240


def read(job):
    i,stacks=job
    dst=P/'pixels'/f'{i}.npz'
    if dst.exists():
        with np.load(dst) as d:
            assert d['site'].tolist()==[j for j,*_ in stacks]
            return len(stacks),int(d['valid'].sum()),int(d['strict'].sum())
    hashes=np.load(OLD/'hash'/f'{i}.npy')
    results=[]
    for j,path,seq in stacks:
        png=[]
        for k,raw in enumerate(seq):
            p=raw.replace(os.environ['JEV_OLD_PREFIX'],os.environ['JEV_NEW_PREFIX'],1)
            with Image.open(p) as im:
                v=crop(im)
            assert hashlib.sha256(v.tobytes()).hexdigest()==hashes[10*j+k]
            png.append(v)
        pages=[]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Corrupt EXIF data.*')
            try:
                with Image.open(path) as im:
                    for k in range(10):
                        im.seek(k)
                        pages.append(crop(im))
            except (OSError,EOFError,TypeError,SyntaxError,ValueError,KeyError) as e:
                print('incomplete',len(pages),type(e).__name__,flush=True)
        valid=len(pages)==10
        if valid:
            gray=np.stack(pages+png).astype(np.float32).mean(-1).reshape(20,-1)
            gray-=gray.mean(-1,keepdims=True)
            gray/=np.maximum(np.linalg.norm(gray,axis=1,keepdims=True),1e-8)
            corr=gray[:10]@gray[10:].T
            hits=int((corr.argmax(1)==np.arange(10)).sum())
            diag=corr.diagonal()
            mae=np.abs(np.asarray(pages,dtype=np.float32)-png).mean()
        else:
            diag,hits,mae=np.zeros(10),0,0.
        results.append(dict(site=j,valid=valid,strict=bool(valid and hits>=9 and diag.min()>=.9),
                            hits=hits,diag=diag,mae=mae,x=pages if valid else png,png=png))
    data={k:np.stack([r[k] for r in results]) for k in results[0]}
    tmp=dst.with_suffix('.tmp.npz')
    np.savez(tmp,**data)
    tmp.replace(dst)
    return len(stacks),int(data['valid'].sum()),int(data['strict'].sum())


if __name__=='__main__':
    os.umask(0o077)
    (P/'pixels').mkdir(parents=True,exist_ok=True)
    jobs=list(inventory())
    assert len(jobs)==342
    total=np.zeros(3,int)
    with ProcessPoolExecutor(8) as pool:
        for j,q in enumerate(pool.map(read,jobs),1):
            total+=q
            if j%25==0 or j==len(jobs):
                print(time.ctime(),j,total,flush=True)
    (P/'pixels.ok').touch()
