"""Original multimodal LOCO, shared-input LOCO, and source-only final heads."""
import hashlib
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch as t

from count_study.train import base as b, seeds, folds, history_check
from study import rows
from .clinical import features, offset
from .loss import new, all_modes, prepare, task
from .pages import P, D

root = P/'fits'


def jobs():
    return [('internal',c,h) for c,h in folds('inner')] + [
        ('internal',c,'outer') for c in b.centers] + [
        ('common',c,'outer') for c in b.centers] + [('common','all','external')]


def filename(kind,c,h,s,m):
    pair = sorted([c,h]) if h not in ('outer','external') else [c,h]
    return root / ('_'.join([kind,*pair,str(s),m])+'.npz')


def stamp():
    files = ['transport/'+v for v in ('loss.py','train.py','PLAN.md','clinical.py')]
    files += ['structured_base.py','jev_interval.py','count_study/objective.py','study.py']
    key = hashlib.sha256(b''.join(Path(f).read_bytes() for f in files))
    for f in ['private/projectedA.npy','private_colpo.npy']:
        with open(f,'rb') as data:
            for part in iter(lambda:data.read(8<<20),b''):
                key.update(part)
    key.update(b.y.tobytes())
    return key.digest()


def fit(kind,c,h,s,m,tr,va,x,off,y,code,smoke=False):
    dst = filename(kind,c,h,s,m)
    cpu = off.cpu().numpy()
    key = hashlib.sha256(code+tr.tobytes()+cpu.tobytes()+dst.name.encode()).hexdigest()
    if not smoke and dst.exists():
        with np.load(dst) as a:
            assert a['signature'].item()==key and np.array_equal(va,a['ids'])
            assert np.isfinite(a['f']).all() and np.isfinite(a['train']).all()
            if h=='external':
                assert dst.with_suffix('.pt').exists()
        return
    t.manual_seed(s)
    rng = np.random.default_rng(s)
    perm = np.random.default_rng(7001+s)
    model = b.Net(x.shape[-1]).cuda()
    optimizer = t.optim.AdamW(model.parameters(),lr=.00012,weight_decay=.02,fused=True)
    logs = []
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for _ in range(1 if smoke else 20):
        order = rng.permutation(tr)
        for j in range(0,len(order),64):
            i = order[j:j+64]
            data = prepare(m,cpu[i],b.y[i],b.groups[i],perm)
            a,v = model(x[i])
            w,z = b.pool(a,v)
            cls = task(m,z,off[i],y[i],data)
            reg = b.penalty(w,v,z,'fullvar',None,None)
            optimizer.zero_grad(set_to_none=True)
            (cls + reg).backward()
            grad = t.stack([u.grad.norm() for u in model.parameters()]).norm()
            optimizer.step()
            logs.append(t.stack([cls.detach(),reg.detach(),grad]))
            if smoke:
                break
    model.eval()
    with t.no_grad():
        if h=='external':
            # No external inputs or outcomes available to the fit routine.
            assert len(va)==0 and len(tr)==984
            val = np.empty(0)
            tmp = dst.with_suffix('.tmp.pt')
            t.save({k:v.detach().cpu() for k,v in model.state_dict().items()},tmp)
            tmp.replace(dst.with_suffix('.pt'))
        else:
            a,v = model(x[va])
            w,z = b.pool(a,v)
            val = (z+off[va]).cpu().numpy()
            assert np.isfinite(val).all() and len(val)==len(va)>0
            assert t.isfinite(w).all() and (w.sum((1,2))-1).abs().max()<1e-5
    logs = t.stack(logs).cpu().numpy()
    assert np.isfinite(logs).all() and logs[:,2].max()>0
    elapsed = time.monotonic()-start
    peak = t.cuda.max_memory_allocated()/2**20
    print(time.strftime('%T'), 'smoke' if smoke else 'fit',dst.stem,round(elapsed,2),round(peak),flush=True)
    if smoke:
        return
    tmp = dst.with_suffix('.tmp.npz')
    np.savez(tmp,ids=va,off=cpu[va],f=val,signature=key,train=logs,seconds=elapsed,
             gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak=peak,params=sum(p.numel() for p in model.parameters()))
    tmp.replace(dst)


def run(worker):
    t.set_num_threads(1)
    root.mkdir(mode=0o700,exist_ok=True)
    print(time.ctime(),t.cuda.get_device_name(),os.environ['CUDA_VISIBLE_DEVICES'])
    code = stamp()
    while t.cuda.mem_get_info()[0]<12*2**30:
        time.sleep(10)
    x0 = t.tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
    assert t.isfinite(x0).all() and x0.shape==(984,12,10,5120)
    y = t.tensor(b.y,device='cuda',dtype=t.float32)
    common = features(rows)
    for k,(kind,c,h) in enumerate(jobs()):
        if k%2!=worker:
            continue
        tr = np.flatnonzero((b.groups!=c)&(b.groups!=h))
        va = np.setdiff1d(np.arange(len(rows)),tr)
        assert len(tr)+len(va)==984 and not np.intersect1d(tr,va).size
        if kind=='internal':
            a,te,x,edge,o,*rest = b.split(x0,c,h)
            assert np.array_equal(a,tr) and np.isin(te,va).all()
            del edge,rest
            history_check(c,h,tr,va,o.cpu().numpy())
        else:
            sd,mu = t.std_mean(x0[tr],dim=(0,1,2))
            x = ((x0-mu)/sd.clamp_min(1e-5)).clamp(-6,6)
            o = t.tensor(offset(common,b.y,tr),device='cuda',dtype=t.float32)
            if h=='external':
                np.savez(P/'source_norm.npz',sd=sd.cpu().numpy(),mu=mu.cpu().numpy())
        if k<2:
            fit(kind,c,h,17,'Bound',tr,va,x,o,y,code,True)
        for s in seeds:
            for m in (new if kind=='internal' else all_modes):
                fit(kind,c,h,s,m,tr,va,x,o,y,code)
        del x,o
        t.cuda.empty_cache()
    print(time.ctime(),'complete',worker)


if __name__=='__main__':
    run(int(sys.argv[1]))
