"""Two resumable workers. No target examples enter any training step."""
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch as t

from transport.train import b, rows, seeds, folds, history_check, features, offset
from .model import ARMS, Paired, losses

P = Path("private/pair_v1")
ROOT = P / "fits"
D = Path("results/pair_v1")
BUDGETS = {"odd": slice(0, 10, 2), "even": slice(1, 10, 2), "first": slice(0, 5)}


def jobs():
    for kind in ("common", "internal"):
        for phase in ("inner", "outer"):
            for c, h in folds(phase):
                yield kind, c, h
        if kind == "common":
            yield kind, "all", "external"


def name(kind, c, h, seed, mode):
    p = (c, h) if h in ("outer", "external") else sorted((c, h))
    return ROOT / ("_".join((kind, *p, str(seed), mode)) + ".npz")


def signature():
    hasher = hashlib.sha256()
    for f in ("pair_study/model.py","pair_study/train.py","pair_study/PLAN.md","jev_interval.py",
              "structured_base.py","study.py","transport/clinical.py","private_colpo.npy","private/projectedA.npy"):
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(8 << 20), b""):
                hasher.update(block)
    hasher.update(b.y.tobytes())
    hasher.update("|".join(b.groups).encode())
    return hasher.digest()


def permutation(seed, external=False):
    r = np.random.default_rng(39101 + seed + (1000 if external else 0))
    return r.random((972 if external else 984, 12))


@t.no_grad()
def held(net, x, o, idx, outer):
    net.eval()
    results = []
    for i in range(0, len(x), 64):
        a, r = x[i:i+64], idx[i:i+64]
        z, d, l, _, ext = net(a, r, replay=outer)
        record = dict(z=z, delta=d, l=l, **ext)
        if outer:
            for key, sel in BUDGETS.items():
                sx = a[:, :, sel].contiguous()
                v, dd, *_ = net(sx, r, (5,)*12)
                record[key] = v+dd
        results.append(record)
    data = {key:t.cat([s[key] for s in results]).cpu().numpy() for key in results[0]}
    data["off"] = o.cpu().numpy()
    data["f"] = data["off"]+data["z"]+data["delta"]
    assert all(np.isfinite(v).all() for v in data.values())
    return data


def fit(task, seed, mode, tr, va, x, off, labels, stamp, smoke=False):
    dst = name(*task, seed, mode)
    key = hashlib.sha256(stamp + dst.name.encode() + tr.tobytes() + off.cpu().numpy().tobytes()).hexdigest()
    is_final = task[2] == "external"
    if dst.exists() and not smoke:
        with np.load(dst) as z:
            assert z["sig"].item() == key and np.array_equal(z["ids"], va)
            assert np.isfinite(z["log"]).all()
            if is_final:
                assert dst.with_suffix(".pt").is_file()
            else:
                assert np.isfinite(z["f"]).all() and len(z["f"]) == len(va)
        return
    t.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = t.as_tensor(permutation(seed).argsort(1), device="cuda")
    net = Paired(mode).cuda()
    opt = t.optim.AdamW(net.parameters(), lr=.00012, weight_decay=.02, fused=True)
    logs = []
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start = time.time()
    for epoch in range(1 if smoke else 20):
        order = rng.permutation(tr)
        for j in range(0, len(order), 64):
            ids = order[j:j+64]
            opt.zero_grad(set_to_none=True)
            total, log = losses(net, x[ids], off[ids], labels[ids], perm[ids])
            total.backward()
            grad = t.stack([p.grad.norm() for p in net.parameters()]).norm()
            opt.step()
            logs.append(t.cat((log, grad[None])))
            if smoke:
                assert all(t.isfinite(p.grad).all() for p in net.parameters())
                if mode != "FullVar":
                    assert net.match.weight.grad.norm().item() > 0
                break
    log = t.stack(logs).cpu().numpy()
    assert np.isfinite(log).all() and log[:, -1].min() > 0
    seconds = time.time()-start
    mbytes = t.cuda.max_memory_allocated() / 2**20
    t.cuda.synchronize()
    begin = time.perf_counter()
    if is_final:
        assert len(va)==0 and len(tr)==984
        tmp = dst.with_suffix(".tmp.pt")
        t.save({k:v.detach().cpu() for k,v in net.state_dict().items()}, tmp)
        tmp.replace(dst.with_suffix(".pt"))
        fields = {}
    else:
        ev = va[:32] if smoke else va
        fields = held(net, x[ev], off[ev], perm[ev], task[2]=="outer" or smoke)
    infer_s = time.perf_counter()-begin
    if not smoke:
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(tmp, sig=key, ids=va, log=log, start=start, elapsed=seconds,
                 infer_s=infer_s, gpu=int(os.environ["CUDA_VISIBLE_DEVICES"]), peak=mbytes,
                 params=sum(p.numel() for p in net.parameters()), **fields)
        tmp.replace(dst)
    print(time.strftime('%H:%M:%S'), 'smoke' if smoke else 'fit', dst.stem,
          round(seconds,3), 's', round(mbytes), 'MiB', 'grad', round(float(log[:, -1].max()),5), flush=True)


def run(worker, smoke=False):
    os.umask(0o077)
    t.set_num_threads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    print(time.ctime(), t.cuda.get_device_name(), 'worker', worker, t.cuda.mem_get_info(), flush=True)
    while t.cuda.mem_get_info()[0] < 12 * 2**30:
        time.sleep(10)
    key = signature()
    x0 = t.tensor(np.load('private/projectedA.npy'), device='cuda', dtype=t.float32)
    assert tuple(x0.shape)==(984,12,10,5120) and t.isfinite(x0).all()
    assert len(set(str(r["key"]) for r in rows))==984 and int(b.y.sum())==303
    labels = t.tensor(b.y, device='cuda', dtype=t.float32)
    common = features(rows)
    for j, task in enumerate(jobs()):
        kind, c, h = task
        tr = np.flatnonzero((b.groups!=c)&(b.groups!=h))
        va = np.flatnonzero((b.groups==c)|(b.groups==h))
        assert len(tr)+len(va)==984 and not np.intersect1d(tr, va).size
        if kind == "internal":
            a, te, x, edge, o, *rest = b.split(x0, c, h)
            assert np.array_equal(a, tr) and np.isin(te,va).all()
            del edge, rest
            history_check(c,h,tr,va,o.cpu().numpy())
        else:
            sd, mu = t.std_mean(x0[tr], dim=(0,1,2))
            x = ((x0-mu)/sd.clamp_min(1e-5)).clamp(-6,6)
            o = t.tensor(offset(common,b.y,tr),device="cuda",dtype=t.float32)
            if h == "external":
                with np.load("private/transport_v1/source_norm.npz") as ref:
                    for k,v in (("mu",mu),("sd",sd)):
                        np.testing.assert_allclose(ref[k],v.cpu().numpy(),atol=1e-6)
        for i, seed in enumerate(seeds):
            for m, mode in enumerate(ARMS):
                if smoke or (j+i+m)%2 == worker:
                    fit(task,seed,mode,tr,va,x,o,labels,key,smoke)
            if smoke:
                return
        del x, o
    print(time.ctime(),"done",worker)


if __name__=="__main__":
    run(int(sys.argv[1]), "smoke" in sys.argv)
