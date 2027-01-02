"""Re-encode both renderings and compare every PNG feature to the prior archive."""
import os
import time
import numpy as np
import torch as t

from transport.encode import encode, load
from .pixels import P,inventory


@t.inference_mode()
def run():
    os.umask(0o077)
    t.set_num_threads(1)
    out=P/'encoded40'
    out.mkdir(exist_ok=True)
    ref=np.load('private/projectedA.npy',mmap_mode='r')
    print(time.ctime(),t.cuda.get_device_name(),t.cuda.mem_get_info())
    while t.cuda.mem_get_info()[0]<8*2**30:
        time.sleep(5)
    net=load()
    count=0
    peakerr=0.
    for step,(i,stacks) in enumerate(inventory(),1):
        src=P/'pixels'/f'{i}.npz'
        dest=out/src.name
        while not src.exists():
            if (P/'pixels.ok').exists():
                raise FileNotFoundError('missing paired inputs')
            time.sleep(2)
        with np.load(src) as d:
            sites=d['site']
            assert sites.tolist()==[j for j,*_ in stacks]
            if not dest.exists():
                x=np.concatenate([d['png'],d['x']]).reshape(-1,224,224,3)
                # BF16 GEMM dispatch can change for a partial batch. Match the
                # original 40-image layout for BOTH formats, discarding padding.
                n=len(x)
                if n%40:
                    x=np.concatenate((x,np.repeat(x[-1:],40-n%40,axis=0)))
                u,v=encode(net,x)[:n].reshape(2,len(sites),10,5120)
                assert np.isfinite(v).all()
                np.testing.assert_allclose(u,ref[i,sites],rtol=1e-5,atol=1e-5)
                err=abs(u-ref[i,sites]).max()
                tmp=dest.with_suffix('.tmp.npz')
                np.savez(tmp,v=v,site=sites,valid=d['valid'],strict=d['strict'],
                         diag=d['diag'],hits=d['hits'],mae=d['mae'],err=err)
                tmp.replace(dest)
            with np.load(dest) as z:
                assert np.array_equal(z['site'],sites) and np.array_equal(z['strict'],d['strict'])
                assert np.isfinite(z['v']).all()
                peakerr=max(peakerr,float(z['err']))
            count+=len(sites)*10
            if step%25==0 or step in (1,342):
                print(time.ctime(),step,count,peakerr,round(t.cuda.max_memory_allocated()/2**20),'MiB')
    assert count==12400
    (P/'encode.ok').touch()


if __name__=='__main__':
    run()
