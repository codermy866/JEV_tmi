"""Build a private, variable-length cache of every readable registered TIFF page."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import os
import time
import numpy as np
from PIL import Image
import warnings

P = Path('private/transport_v1')
D = Path('results/transport_v1')
dataset = Path(os.environ['JEV_DATA_ROOT'])
reg = dataset / '15_postlock_external' / 'external_inputs.jsonl'


def manifest():
    rows = [json.loads(line) for line in reg.read_text().splitlines() if line]
    assert len(rows) == len(set(r['patient_key'] for r in rows)) == 972
    assert all(r['colposcopy_image'] is None for r in rows)
    return rows


def crop(im):
    w, h = im.size
    size = (int(256*w/h),256) if w >= h else (256,int(256*h/w))
    img = im.convert('RGB').resize(size,Image.Resampling.BILINEAR)
    l = round((img.width-224)/2)
    t = round((img.height-224)/2)
    return np.array(img.crop((l,t,l+224,t+224)))


def read_one(job):
    i,row = job
    raw = row['oct_images']
    dest = P/'pixels'/f'{i}.npz'
    keys = sorted(raw, key=int)
    signature = sha256(json.dumps([row['patient_key'],raw],sort_keys=True).encode()).hexdigest()
    if dest.exists():
        with np.load(dest) as d:
            assert d['signature'].item()==signature
            return len(d['site']), int(d['errors'].sum())
    xs, sites, pages, dimensions, hashed = [], [], [], [], []
    errors = np.zeros(12,int)
    warning = np.zeros(12,int)
    for key in keys:
        j = int(key)-1
        assert 0 <= j < 12 and row['site_valid_mask'][j]
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter('always')
            try:
                with Image.open(raw[key]) as im:
                    frame = 0
                    while True:
                        try:
                            im.seek(frame)
                        except EOFError:
                            break
                        im.load()
                        x = crop(im)
                        xs.append(x)
                        hashed.append(sha256(x.tobytes()).hexdigest())
                        sites.append(j)
                        pages.append(frame)
                        dimensions.append(im.size)
                        frame += 1
            except (OSError,ValueError,SyntaxError,KeyError,TypeError,IndexError) as exc:
                errors[j] = 1
                print('read error',i,j,type(exc).__name__,flush=True)
            warning[j] = len(records)
    assert len(xs)>0
    tmp = dest.with_suffix('.tmp.npz')
    np.savez(tmp,x=np.stack(xs),site=sites,page=pages,dims=dimensions,hash=hashed,
             errors=errors,warnings=warning,signature=signature)
    tmp.replace(dest)
    return len(xs),int(errors.sum())


if __name__ == '__main__':
    os.umask(0o077)
    rows = manifest()
    assert len({v for r in rows for v in r['oct_images'].values()}) == 10776
    order = np.random.default_rng(643).permutation(len(rows))
    print('start',time.ctime(),len(rows),flush=True)
    n = e = 0
    with ProcessPoolExecutor(10) as pool:
        for k,(count,errors) in enumerate(pool.map(read_one,[(i,rows[i]) for i in order])):
            n += count
            e += errors
            if (k+1)%40==0 or k+1==len(rows):
                print(time.ctime(),k+1,n,e,flush=True)
    (P/'pixels.ok').touch()
