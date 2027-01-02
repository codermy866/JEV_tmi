"""Locked inference on the previously evaluated three-centre TIFF archive."""
import os
from collections import defaultdict
import time
import hashlib
import json
import numpy as np
import torch as t
from .model import ARMS, REPLAYS, Paired, branch
from .train import P, b, seeds, name, rows, permutation
from transport.pages import P as OLD
from transport.audit import cohort
from transport.clinical import features, predict


def decompose(mat):
    k = mat.size(-1)
    m = mat[:,1] - mat[:,0]
    r = m - m.mean(-1,keepdim=True) - m.mean(-2,keepdim=True) + m.mean((-1,-2),keepdim=True)
    sd = (r.square().sum((-1,-2))/(k*k*max(k-1,1))).sqrt()
    specific = r.diagonal(dim1=-2,dim2=-1).mean(-1)
    top = (mat.argmax(-1)==t.arange(k,device=m.device)).double().mean(-1)
    return dict(specific=specific,perm_sd=sd,row_score=branch(mat, "Rows")[0],
                top0=top[:,0],top1=top[:,1])


@t.inference_mode()
def score():
    os.umask(0o077)
    t.set_num_threads(1)
    assert (P/'recheck.ok').exists()
    rec, revision = cohort()
    assert len(rec) == 972
    n = np.load(OLD/'subsets.npz')['n']
    sites = np.zeros(len(n), int)
    batch = defaultdict(list)
    for i, row in enumerate(rec):
        with np.load(OLD/'features'/f'{i}.npz') as f:
            signature = hashlib.sha256(json.dumps([row["patient_key"],row["oct_images"]],
                                       sort_keys=True).encode()).hexdigest()
            assert f["signature"].item() == signature and f["revision"].item() == revision
            s, page = f['site'], f['page']
        assert set(np.unique(s)) == {int(j)-1 for j in row['oct_images']}
        ids, counts = np.unique(s, return_counts=True)
        assert np.array_equal(np.repeat(ids, counts), s)
        assert np.array_equal(np.concatenate([np.arange(k) for k in counts]), page)
        assert counts.min() >= 2 and counts.sum() == n[i]
        sites[i] = len(ids)
        batch[tuple(int(c) for c in counts)].append(i)
    assert sites.sum() == 10776 and n.sum() == 90166
    assert np.sum(sites == 1) == 4
    # Only the three clinical fields enter predict. The diagnostic labels
    # passed to the regression are source labels.
    off = predict(features(rows),b.y,np.arange(984),features(rec)).astype(np.float32)
    np.testing.assert_allclose(np.load(OLD/'external_clinical.npy')[0], off, atol=1e-6)
    with np.load(OLD/'source_norm.npz') as src:
        mu = t.as_tensor(src['mu'], device="cuda")
        sd = t.as_tensor(src['sd'], device="cuda").clamp_min(1e-5)
    heads = {}
    perms = [permutation(s, external=True) for s in seeds]
    pred = {}
    for m in ARMS:
        for j,s in enumerate(seeds):
            net = Paired(m)
            file = name("common","all","external",s,m).with_suffix(".pt")
            net.load_state_dict(t.load(file, map_location="cpu", weights_only=True))
            heads[m,j] = net.cuda().eval()
        pred[m] = {k:np.full((3,len(rec)), np.nan) for k in
                   ['z','delta','l0','l1'] + (list(REPLAYS)+["specific","perm_sd","row_score","top0","top1"] if m == "Exact" else [])}
    # Each patient retains all readable sites/pages. Group by identical lengths only for batching.
    for sizes, members in sorted(batch.items()):
        for ix in range(0,len(members),32):
            ind = members[ix:ix+32]
            frames = []
            for i in ind:
                with np.load(OLD/'features'/f'{i}.npz') as data:
                    frames.append(data["features"])
            x = t.as_tensor(np.stack(frames),device="cuda")
            assert x.shape == (len(ind),sum(sizes),5120)
            x = ((x-mu)/sd).clamp(-6,6)[:,None]
            idx = [t.as_tensor(p[ind,:len(sizes)].argsort(1),device="cuda") for p in perms]
            for (m,j),net in heads.items():
                z,d,l,_,extra = net(x,idx[j],sizes,replay=True)
                if m == "Exact":
                    # Exploratory post-lock decomposition on the frozen final heads only.
                    h = net.proj(x).flatten(1,2)
                    mat = net.matrix(h, net.value(h).squeeze(-1), sizes, idx[j], "Exact").double()
                    t.testing.assert_close(branch(mat,"Exact")[0],d.double(),atol=2e-5,rtol=1e-5)
                    extra.update(decompose(mat))
                for key,v in dict(z=z,delta=d,l0=l[:,0],l1=l[:,1],**extra).items():
                    assert np.isnan(pred[m][key][j,ind]).all()
                    pred[m][key][j,ind] = v.cpu().numpy()
    for m,values in pred.items():
        assert all(np.isfinite(v).all() for v in values.values())
        assert np.all(values["delta"][:, sites == 1] == 0.)
        data = dict(**values,off=off,sites=sites)
        dst = P / ("transfer_"+m+".npz")
        if dst.exists():
            with np.load(dst) as old:
                for key,v in data.items():
                    np.testing.assert_allclose(v,old[key],atol=1e-5)
        else:
            tmp = dst.with_suffix(".tmp.npz")
            np.savez(tmp,**data)
            tmp.replace(dst)
    print(time.ctime(), "verified all transfer predictions", len(rec), "subjects",len(heads),"heads",
          int((sites==1).sum()), "single-site fallbacks",flush=True)


if __name__ == "__main__":
    score()
