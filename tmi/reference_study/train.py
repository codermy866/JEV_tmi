"""Two disjoint workers for nested common-input fits only. No target inputs."""
from pathlib import Path
import hashlib
import os
import sys
import time
import numpy as np
import torch as t
from torch.nn import functional as F

from pair_study.train import b, rows, seeds, features, offset, folds, name as old_name
from .model import ARMS, inputs, check

P=Path('private/reference_v1')
ROOT=P/'fits'
D=Path('results/reference_v1')
JOBS=folds('inner')+folds('outer')+[('all','external')]


def name(c,h,s,m):
    a,b=(c,h) if h in ('outer','external') else sorted([c,h])
    return ROOT/f'{a}_{b}_{s}_{m}.npz'


def signature():
    sig=hashlib.sha256()
    for path in ('reference_study/PLAN.md','reference_study/train.py','reference_study/model.py',
                 'transport/clinical.py','jev_interval.py','study.py','private/projectedA.npy'):
        with open(path,'rb') as f:
            for block in iter(lambda:f.read(8<<20),b''):
                sig.update(block)
    sig.update(b.y.tobytes())
    sig.update('|'.join(b.groups).encode())
    return sig.digest()


def fit(c,h,s,m,tr,va,x,off,y,stamp,smoke):
    path=name(c,h,s,m)
    save=h=='external' or (h=='outer' and c=='xiangyang')
    token=hashlib.sha256(stamp+path.name.encode()+tr.tobytes()+off.cpu().numpy().tobytes()).hexdigest()
    if path.exists() and not smoke:
        with np.load(path) as d:
            assert token==d['sig'].item() and np.array_equal(va,d['ids'])
            assert np.isfinite(d['log']).all() and np.isfinite(d['z']).all()
            if save:
                assert d['weights'].item()==hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest()
        return
    t.manual_seed(s)
    rng=np.random.default_rng(s)
    net=b.Net(5120).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
    logs=[]
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start=time.time()
    for _ in range(1 if smoke else 20):
        order=rng.permutation(tr)
        for j in range(0,len(order),64):
            ids=order[j:j+64]
            opt.zero_grad(set_to_none=True)
            a,v=net(x[ids])
            w,z=b.pool(a,v)
            ce=F.binary_cross_entropy_with_logits(off[ids]+z,y[ids])
            reg=b.penalty(w,v,z,'fullvar',None,None)
            (ce+reg).backward()
            norm=t.stack([p.grad.norm() for p in net.parameters()]).norm()
            logs.append(t.stack((ce.detach(),reg.detach(),norm)))
            opt.step()
            if smoke:
                break
    log=t.stack(logs).cpu().numpy()
    assert np.isfinite(log).all() and log[:,-1].min()>0
    train_s=time.time()-start
    net.eval()
    ev=va[:32] if smoke else va
    with t.no_grad():
        pred=t.cat([b.pool(*net(q))[1] for q in x[ev].split(64)]).cpu().numpy() if len(ev) else np.empty(0)
    assert np.isfinite(pred).all() and pred.shape==ev.shape
    peak=t.cuda.max_memory_allocated()/2**20
    if not smoke:
        assert len(log)==20*((len(tr)+63)//64)
        o=off[va].cpu().numpy()
        baseline_delta=0.
        with np.load(old_name('common',c,h,s,'FullVar')) as r:
            np.testing.assert_array_equal(va,r['ids'])
            if len(va):
                np.testing.assert_allclose(o,r['off'],atol=1e-6)
                if m=='FullVar':
                    baseline_delta=float(np.max(abs(pred-r['z'])))
        weights=''
        if save:
            tmp=path.with_suffix('.tmp.pt')
            t.save({k:p.detach().cpu() for k,p in net.state_dict().items()},tmp)
            weights=hashlib.sha256(tmp.read_bytes()).hexdigest()
            tmp.replace(path.with_suffix('.pt'))
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,ids=va,off=o,z=pred,log=log,sig=token,weights=weights,
                 gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),start=start,train_s=train_s,
                 peak=peak,params=sum(p.numel() for p in net.parameters()),parity=baseline_delta)
        tmp.replace(path)
    print(time.strftime('%T'),'smoke' if smoke else 'fit',path.stem,
          round(train_s,3),'s',round(peak),'MiB',float(norm),flush=True)


def run(worker):
    os.umask(0o077)
    t.set_num_threads(1)
    check()
    ROOT.mkdir(parents=True,exist_ok=True)
    print(time.ctime(),worker,t.cuda.get_device_name(),t.cuda.mem_get_info(),flush=True)
    while t.cuda.mem_get_info()[0]<16*2**30:
        time.sleep(10)
    sig=signature()
    x0=t.as_tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
    assert x0.shape==(984,12,10,5120) and t.isfinite(x0).all()
    assert len(set(str(r['key']) for r in rows))==984 and b.y.sum()==303 and len(b.centers)==5
    y=t.tensor(b.y,dtype=t.float32,device='cuda')
    for j,(c,h) in enumerate(JOBS):
        if j%2!=worker:
            continue
        tr=np.flatnonzero((b.groups!=c)&(b.groups!=h))
        va=np.flatnonzero((b.groups==c)|(b.groups==h))
        assert len(tr)+len(va)==984 and not np.intersect1d(tr,va).size
        assert not set(b.groups[tr]).intersection(b.groups[va])
        sd,mu=t.std_mean(x0[tr],dim=(0,1,2))
        if h=='external':
            with np.load('private/transport_v1/source_norm.npz') as r:
                for key,val in [('mu',mu),('sd',sd)]:
                    np.testing.assert_allclose(val.cpu().numpy(),r[key],atol=1e-6)
        x=((x0-mu)/sd.clamp_min(1e-5)).flatten(1,2)
        o=t.tensor(offset(features(rows),b.y,tr),dtype=t.float32,device='cuda')
        if j<2:
            for m in ARMS:
                # Touch training examples only during the gradient smoke test.
                subset=tr[:96]
                a=inputs(x[subset],m,seeds[0]).view(-1,12,10,5120)
                fit(c,h,seeds[0],m,np.arange(64),np.arange(64,96),a,o[subset],y[subset],sig,True)
                del a
        for m in ARMS:
            for i,s in enumerate(seeds):
                if i==0 or m=='Fake':
                    a=inputs(x,m,s).view(-1,12,10,5120)
                fit(c,h,s,m,tr,va,a,o,y,sig,False)
                if i==len(seeds)-1 or m=='Fake':
                    del a
        del x
    (P/f'worker{worker}.ok').touch()
    print(time.ctime(),'done',worker)


if __name__=='__main__':
    run(int(sys.argv[1]))
