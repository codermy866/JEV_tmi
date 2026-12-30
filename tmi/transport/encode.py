"""Frozen Projected A features, with private per-record locks and a source parity test."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import time

import numpy as np
import torch as t
from phys_tokens import load, patches
from .pages import P, dataset, manifest


@t.inference_mode()
def encode(net, x):
    blocks = []
    for a in t.as_tensor(x,device='cuda').split(40):
        grid = t.tensor([[1,14,14]]*len(a),device='cuda')
        h = net(patches(a),grid_thw=grid)
        blocks.append(h.pooler_output.reshape(len(a),49,5120).float().mean(1).cpu())
    return t.cat(blocks).numpy()


def main():
    os.umask(0o077)
    t.set_num_threads(1)
    print('start',time.ctime(),t.cuda.get_device_name(),os.environ['CUDA_VISIBLE_DEVICES'])
    while t.cuda.mem_get_info()[0] < 8 * 2**30:
        time.sleep(10)
    net = load()
    path = dataset/'197_rime_jev_20261012/INPUT_LOCK.json'
    key = json.loads(path.read_text())['bundle_revision']
    expected = np.load('private/projectedA.npy',mmap_mode='r')
    src = Path(os.environ['JEV_PHYSICAL_CACHE']).parent/'pixels'
    with np.load(src/'0.npz') as a:
        z = encode(net,a['x'][:40])
    true = expected[0].reshape(120,-1)[:40]
    print('reference max error',abs(z-true).max(),flush=True)
    np.testing.assert_allclose(z,true,rtol=1e-5,atol=1e-5)
    n = len(manifest())
    start = time.monotonic()
    completed = 0
    seen = set()
    while len(seen)<n:
        for p in (P/'features').glob('[0-9]*.npz'):
            if p.stem.isdigit():
                seen.add(int(p.stem))
        ready = [p for p in (P/'pixels').glob('[0-9]*.npz') if p.stem.isdigit() and int(p.stem) not in seen]
        if not ready and len(seen)<n:
            time.sleep(2)
        for p in ready:
            i = int(p.stem)
            dest = P/'features'/p.name
            with dest.with_suffix('.lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if dest.exists():
                    seen.add(i)
                    continue
                with np.load(p) as d:
                    x = d['x']
                    features=encode(net,x)
                    assert features.shape==(len(x),5120) and np.isfinite(features).all()
                    tmp = dest.with_suffix('.tmp.npz')
                    np.savez(tmp,features=features,revision=key,signature=d['signature'],
                             site=d['site'],page=d['page'],digest=hashlib.sha256(d['hash'].tobytes()).hexdigest())
                    tmp.replace(dest)
                seen.add(i)
                completed += 1
                if completed == 1 or completed%20==0:
                    print(time.ctime(),completed,len(seen),round(time.monotonic()-start),
                          round(t.cuda.max_memory_allocated()/2**20),'MiB',flush=True)
    print('complete',time.ctime(),completed)


if __name__=='__main__':
    main()
