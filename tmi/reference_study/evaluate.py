"""Frozen inference for unseen-in-fitting patients. No target fitting or cut selection."""

import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch as t

from transport.audit import cohort
from transport.clinical import features, predict
from transport.pages import P as OLD

from .train import ARMS, P, b, inputs, name, rows, seeds


def load_heads(c, h):
    models = {}
    for m in ARMS:
        for s in seeds:
            p = name(c, h, s, m)
            with np.load(p) as d:
                assert (
                    hashlib.sha256(p.with_suffix(".pt").read_bytes()).hexdigest()
                    == d["weights"].item()
                )
            net = b.Net(5120)
            net.load_state_dict(
                t.load(p.with_suffix(".pt"), map_location="cpu", weights_only=True)
            )
            models[m, s] = net.eval().cuda()
    return models


def save(filename, **kw):
    assert all(np.isfinite(v).all() for v in kw.values())
    dst = P / filename
    if dst.exists():
        with np.load(dst) as old:
            assert set(old.files) == set(kw)
            for k, v in kw.items():
                np.testing.assert_allclose(v, old[k], atol=1e-5)
    else:
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(tmp, **kw)
        tmp.replace(dst)


@t.inference_mode()
def transfer():
    rec, rev = cohort()
    assert len(rec) == 972 and (OLD / "audit.ok").is_file()
    n = np.load(OLD / "subsets.npz")["n"]
    batch = defaultdict(list)
    src = set(np.concatenate([np.load(OLD / "hash" / f"{i}.npy") for i in range(984)]))
    seen = {}
    for i, r in enumerate(rec):
        with (
            np.load(OLD / "features" / f"{i}.npz") as d,
            np.load(OLD / "pixels" / f"{i}.npz") as pix,
        ):
            sig = hashlib.sha256(
                json.dumps([r["patient_key"], r["oct_images"]], sort_keys=True).encode()
            ).hexdigest()
            assert (
                d["signature"].item() == sig == pix["signature"].item()
                and d["revision"].item() == rev
            )
            hashes = pix["hash"]
            assert d["digest"].item() == hashlib.sha256(hashes.tobytes()).hexdigest()
            for key in hashes:
                assert key not in src and seen.setdefault(key, i) == i
            site, page = d["site"], d["page"]
            assert np.array_equal(pix["site"], site) and np.array_equal(
                pix["page"], page
            )
        ids, counts = np.unique(site, return_counts=True)
        assert set(ids) == {int(j) - 1 for j in r["oct_images"]}
        np.testing.assert_array_equal(site, np.repeat(ids, counts))
        np.testing.assert_array_equal(
            page, np.concatenate([np.arange(k) for k in counts])
        )
        assert counts.min() >= 2 and counts.sum() == n[i] == len(hashes)
        batch[tuple(map(int, counts))].append(i)
    assert n.sum() == 90166 and sum(len(k) * len(v) for k, v in batch.items()) == 10776
    assert sum(len(v) for k, v in batch.items() if len(k) == 1) == 4
    off = predict(features(rows), b.y, np.arange(984), features(rec)).astype(np.float32)
    np.testing.assert_allclose(
        np.load(OLD / "external_clinical.npy")[0], off, atol=1e-6
    )
    with np.load(OLD / "source_norm.npz") as r:
        mu = t.as_tensor(r["mu"], device="cuda")
        sd = t.as_tensor(r["sd"], device="cuda").clamp_min(1e-5)
    models = load_heads("all", "external")
    vals = {m: np.full((3, len(rec)), np.nan) for m in ARMS}
    for sizes, indices in sorted(batch.items()):
        for k in range(0, len(indices), 32):
            ind = indices[k : k + 32]
            views = []
            for i in ind:
                with np.load(OLD / "features" / f"{i}.npz") as d:
                    views.append(d["features"])
            x = (t.as_tensor(np.stack(views), device="cuda") - mu) / sd
            assert (
                tuple(x.shape) == (len(ind), sum(sizes), 5120) and t.isfinite(x).all()
            )
            for (m, s), net in models.items():
                a = inputs(x, m, s, sizes)
                z = b.pool(*net(a[:, None]))[1]
                j = list(seeds).index(s)
                assert np.isnan(vals[m][j, ind]).all()
                vals[m][j, ind] = z.cpu().numpy()
    with np.load("private/pair_v1/transfer_FullVar.npz") as ref:
        print(
            "max previous transfer FullVar discrepancy",
            abs(ref["z"] - vals["FullVar"]).max(),
        )
    save("external.npz", off=off, **vals)
    print(
        time.ctime(), "all 972 external patients, 10776 sites and 90166 pages checked"
    )


@t.inference_mode()
def paired():
    assert (P / "encode.ok").is_file()
    c = "xiangyang"
    models = load_heads(c, "outer")
    ids = np.flatnonzero(b.groups == c)
    tr = np.flatnonzero(b.groups != c)
    source = t.as_tensor(np.load("private/projectedA.npy"), device="cuda")
    sd, mu = t.std_mean(source[tr], dim=(0, 1, 2))
    x = source[ids]
    del source
    masks = {u: np.zeros((len(ids), 12), bool) for u in ("strict", "valid")}
    alt = x.clone()
    for j, i in enumerate(ids):
        path = P / "encoded40" / f"{i}.npz"
        if path.exists():
            with np.load(path) as f:
                for mode, mask in masks.items():
                    mask[j, f["site"]] = f[mode]
                alt[j, f["site"]] = t.as_tensor(f["v"], device="cuda")
    assert (masks["strict"] <= masks["valid"]).all()
    raw = ((x - mu) / sd.clamp_min(1e-5)).flatten(1, 2)
    diff = (alt - x) / sd.clamp_min(1e-5)
    del alt, x
    for mode, mask in masks.items():
        dx = (diff * t.as_tensor(mask, device="cuda")[:, :, None, None]).flatten(1, 2)
        dc = dx.mean(1, keepdim=True)
        ratio = dc.square().mean((1, 2)) / dx.square().mean((1, 2)).clamp_min(1e-20)
        assert ((ratio >= 0) & (ratio <= 1.00001)).all()
        fields = {}
        for m in ARMS:
            arr = []
            for s in seeds:
                net = models[m, s]

                def score(q, m=m, s=s, net=net):
                    a = inputs(q, m, s).view(-1, 12, 10, 5120)
                    return b.pool(*net(a))[1]

                outputs = []
                for a, d, g in zip(raw.split(32), dx.split(32), dc.split(32), strict=True):
                    outputs.append(
                        t.stack(
                            [score(a), score(a + d), score(a + g), score(a + d - g)]
                        )
                    )
                v = t.cat(outputs, dim=1).cpu().numpy()
                with np.load(name(c, "outer", s, m)) as old:
                    np.testing.assert_array_equal(old["ids"], ids)
                    np.testing.assert_allclose(v[0], old["z"], atol=2e-5)
                if m not in ("FullVar", "Shared"):
                    np.testing.assert_allclose(v[[0, 1]], v[[2, 3]], atol=2e-5)
                if m == "Shared":
                    np.testing.assert_allclose(v[[0, 1]], v[[3, 2]], atol=2e-5)
                arr.append(v)
            fields[m] = np.stack(arr)
        save(
            f"paired_{mode}.npz",
            ids=ids,
            mask=mask,
            energy=ratio.cpu().numpy(),
            **fields,
        )
        print(
            time.ctime(),
            mode,
            int(mask.any(1).sum()),
            int(mask.sum()),
            "sites, parity OK",
        )


if __name__ == "__main__":
    os.umask(0o077)
    t.set_num_threads(1)
    assert all((P / f"worker{i}.ok").is_file() for i in range(2))
    print(time.ctime(), t.cuda.get_device_name(), t.cuda.mem_get_info())
    while t.cuda.mem_get_info()[0] < 10 * 2**30:
        time.sleep(10)
    {"transfer": transfer, "paired": paired}[sys.argv[1]]()
