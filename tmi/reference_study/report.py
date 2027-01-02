"""Hospital macro-averages, stratified paired intervals, and training audit."""

import hashlib
import sys
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from pair_study.precision import calc
from pair_study.report import (
    W,
    adjust,
    bootstrap,
    cut_data,
    interval,
    manifest,
    metrics,
    sample,
    threshold,
)

from .train import ARMS, JOBS, D, P, b, features, name, offset, rows, seeds, signature

METHODS = ("clinical",) + ARMS


def write(tab, stem):
    assert len(tab) > 0 and not tab.isna().any().any()
    assert np.isfinite(tab.select_dtypes("number")).all().all()
    assert not set(tab.columns) & {
        "ids",
        "id",
        "predict",
        "probability",
        "case_id",
        "filename",
        "path",
        "patient_key",
        "hpv",
        "age",
        "tct",
        "label",
        "features",
    }
    for k, s in tab.select_dtypes("object").items():
        assert k in {
            "center",
            "method",
            "ref",
            "metric",
            "family",
            "phase",
            "held1",
            "held2",
            "subset",
            "kind",
        }
        assert s.str.fullmatch("[A-Za-z0-9_]+").all()
    D.mkdir(exist_ok=True, parents=True)
    path = D / (stem + ".csv")
    if path.exists():
        pd.testing.assert_frame_equal(
            tab.reset_index(drop=True),
            pd.read_csv(path),
            check_dtype=False,
            rtol=1e-7,
            atol=1e-9,
        )
    else:
        tab.to_csv(path, mode="x", index=False)


def audit():
    sig = signature()
    records = []
    unique = set()
    for c, h in JOBS:
        tr = np.flatnonzero((b.groups != c) & (b.groups != h))
        va = np.flatnonzero((b.groups == c) | (b.groups == h))
        assert not np.intersect1d(tr, va).size and len(tr) + len(va) == 984
        off = offset(features(rows), b.y, tr).astype(np.float32)
        for s in seeds:
            for m in ARMS:
                path = name(c, h, s, m)
                with np.load(path) as d:
                    token = hashlib.sha256(
                        sig + path.name.encode() + tr.tobytes() + off.tobytes()
                    ).hexdigest()
                    assert token == d["sig"].item() and token not in unique
                    unique.add(token)
                    np.testing.assert_array_equal(d["ids"], va)
                    np.testing.assert_array_equal(d["off"], off[va])
                    assert d["z"].shape == va.shape and np.isfinite(d["z"]).all()
                    if h == "external" or (h == "outer" and c == "xiangyang"):
                        assert (
                            hashlib.sha256(
                                path.with_suffix(".pt").read_bytes()
                            ).hexdigest()
                            == d["weights"].item()
                        )
                    log = d["log"]
                    n = (len(tr) + 63) // 64
                    assert (
                        log.shape == (20 * n, 3)
                        and np.isfinite(log).all()
                        and log.min() >= 0
                    )
                    assert log[:, 2].min() > 0 and int(d["params"]) == 1328258
                    phase = h if h in ("external", "outer") else "inner"
                    records.append(
                        {
                            "phase": phase,
                            "held1": c,
                            "held2": h,
                            "method": m,
                            "seed": s,
                            "n_train": len(tr),
                            "n_hold": len(va),
                            "gpu": int(d["gpu"]),
                            "train_s": float(d["train_s"]),
                            "peak_mib": float(d["peak"]),
                            "parameters": int(d["params"]),
                            "steps": len(log),
                            "initial_ce": log[:n, 0].mean(),
                            "last_ce": log[-n:, 0].mean(),
                            "last_reg": log[-n:, 1].mean(),
                            "min_grad": log[:, 2].min(),
                            "max_grad": log[:, 2].max(),
                            "reference_max_error": float(d["parity"]),
                        }
                    )
    df = pd.DataFrame(records)
    assert len(unique) == 288 and df.groupby(["method", "seed"]).size().eq(16).all()
    assert df.groupby("gpu").size().to_dict() == {0: 144, 1: 144}
    write(df, "training_audit")
    print(
        time.ctime(),
        "verified fits",
        len(unique),
        "reference max error",
        df.reference_max_error.max(),
    )


@lru_cache(None)
def read(c, h, m):
    target = c if h == "outer" else h
    ids = np.flatnonzero(b.groups == target)
    zlist, olist = [], []
    for s in seeds:
        with np.load(name(c, h, s, "FullVar" if m == "clinical" else m)) as d:
            ind = b.groups[d["ids"]] == target
            np.testing.assert_array_equal(d["ids"][ind], ids)
            olist.append(d["off"][ind].astype(float))
            zlist.append(
                np.zeros(len(ids)) if m == "clinical" else d["z"][ind].astype(float)
            )
    return np.stack(olist), np.stack(zlist)


@lru_cache(None)
def cuts(c, m):
    vals = []
    y, w = cut_data("external" if c is None else "common", c)
    for h in b.centers:
        if h == c:
            continue
        off, z = read(h, "outer", m) if c is None else read(c, h, m)
        vals.append(off + z)
    a = np.concatenate(vals, axis=1)
    assert a.shape == (3, len(y))
    ts = [threshold(f, y, w) for f in a]
    assert all((f[y == 1] >= t[0]).mean() >= 0.90 for f, t in zip(a, ts, strict=True))
    return np.stack(ts)


def read_external(mask, m):
    with np.load(P / "external.npz") as d:
        o = np.tile(d["off"][mask].astype(float), (3, 1))
        z = d[m][:, mask] if m != "clinical" else np.zeros_like(o)
    return o, z


def effect(method, ref, metric, delta):
    return dict(
        method=method, ref=ref, metric=metric, delta=delta[0], **interval(delta[1:])
    )


def compare(ext, scores):
    main = [("Center", "FullVar", "nll"), ("Center", "FullVar", "auc")]
    mechanism = [("Center", r, "auc") for r in ("Shared", "Within", "clinical")] + [
        ("LeaveSite", "Fake", "auc")
    ]
    transfer = main + [("Center", "clinical", k) for k in ("nll", "auc")]
    groups = {"transfer": transfer} if ext else {"mechanism": mechanism}
    tables = []
    for family, tests in groups.items():
        q = [effect(m, r, k, scores[m][k] - scores[r][k]) for m, r, k in tests]
        tables.append(adjust(pd.DataFrame(q)).assign(family=family))
    if not ext:
        q = [effect(m, r, k, scores[m][k] - scores[r][k]) for m, r, k in main]
        # Joint gate on the interval estimates, unadjusted p-values descriptive only.
        write(pd.DataFrame(q), "source_primary")
    return pd.concat(tables, ignore_index=True)


def run(kind):
    assert kind in ("source", "external")
    ext = kind == "external"
    if ext:
        rows = manifest()
        G = np.asarray([r["center"] for r in rows])
        Y = np.asarray([int(r["y"]) for r in rows])
        assert len(Y) == 972 and Y.sum() == 235
    else:
        G, Y = b.groups, b.y.astype(int)
        assert len(Y) == 984 and Y.sum() == 303
    detail, thr = [], []
    draws = {m: [] for m in METHODS}
    for j, c in enumerate(sorted(set(G))):
        sel = G == c
        y = Y[sel]
        w = sample(y, j) if ext else np.vstack((np.ones(len(y)), W[c])).astype(np.int16)
        assert w.shape == (10001, len(y)) and (w[:, y == 1].sum(1) == y.sum()).all()
        for m in METHODS:
            o, z = read_external(sel, m) if ext else read(c, "outer", m)
            if m == "clinical":
                ref = o
            np.testing.assert_array_equal(o, ref)
            f = o + z
            assert f.shape == (3, len(y)) and np.isfinite(f).all()
            ts = cuts(None if ext else c, m)
            for i, s in enumerate(seeds):
                q = {"method": m, "center": c, "seed": s}
                lo, hi = np.quantile(ts[i, 1:], [0.025, 0.975])
                thr.append(
                    dict(
                        **q,
                        cut=ts[i, 0],
                        low=lo,
                        high=hi,
                        n_source=984 if ext else 984 - len(y),
                    )
                )
                pos, neg = z[i, y == 1].mean(), z[i, y == 0].mean()
                detail.append(
                    dict(
                        **q,
                        n=len(y),
                        positives=y.sum(),
                        **metrics(y, f[i], ts[i, 0]),
                        oct_sd=z[i].std(),
                        oct_pos=pos,
                        oct_neg=neg,
                        oct_gap=pos - neg,
                    )
                )
            a = bootstrap(w, y, f, ts)
            a["ap"], a["ece"] = np.mean([calc(y, v, w) for v in f], axis=0)
            for label, suffix in [(0, "neg"), (1, "pos")]:
                chosen = y == label
                sub = w[:, chosen].astype(float) / chosen.sum()
                a["oct_" + suffix] = sub @ z[:, chosen].mean(0)
                a["nll_" + suffix] = sub @ np.logaddexp(
                    0, (1 - 2 * label) * f[:, chosen]
                ).mean(0)
            a["oct_gap"] = a["oct_pos"] - a["oct_neg"]
            draws[m].append(a)
        print(time.ctime(), kind, c, len(y), "scored", flush=True)
    d = pd.DataFrame(detail)
    assert len(d) == len(METHODS) * len(set(G)) * 3
    centers = d.drop(columns="seed").groupby(["method", "center"]).mean()
    tab = centers.drop(columns=["n", "positives"]).groupby("method").mean()
    for k in ("auc", "se", "sp"):
        tab["worst_" + k] = centers[k].groupby("method").min()
    tab["worst_nll"] = centers.nll.groupby("method").max()
    tab["seed_sd_auc"] = (
        d.groupby(["method", "seed"]).auc.mean().groupby("method").std()
    )
    ci, scores = [], {}
    for m, dd in draws.items():
        scores[m] = {}
        for k in dd[0]:
            v = np.mean([e[k] for e in dd], axis=0)
            np.testing.assert_allclose(tab.loc[m, k], v[0], atol=1e-9)
            scores[m][k] = v
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            ci.append({"method": m, "metric": k, "value": v[0], "low": lo, "high": hi})
    paired = compare(ext, scores)
    diff = [
        effect(m, r, k, scores[m][k] - scores[r][k])
        for m, r in [
            ("Center", "clinical"),
            ("Center", "FullVar"),
            ("Center", "Shared"),
            ("Center", "Within"),
            ("LeaveSite", "Fake"),
            ("LeaveSite", "Center"),
            ("FullVar", "clinical"),
            ("Shared", "clinical"),
        ]
        for k in scores[m]
    ]
    for filename, df in [
        ("detail", d),
        ("thresholds", pd.DataFrame(thr)),
        ("centers", centers.reset_index()),
        ("summary", tab.reset_index()),
        ("intervals", pd.DataFrame(ci)),
        ("paired", paired),
        ("descriptive", pd.DataFrame(diff)),
    ]:
        write(df, kind + "_" + filename)
    print(tab[["auc", "ap", "nll", "se", "sp", "oct_pos", "oct_neg"]].round(5))


if __name__ == "__main__":
    if sys.argv[1] == "source":
        audit()
    run(sys.argv[1])
