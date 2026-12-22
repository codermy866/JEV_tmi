import os, sys, hashlib, json
import pandas as pd
from predictive_evidence import (
    SEEDS,
    Data,
    config,
    configs,
    controls,
    train,
    masks,
    R,
    Path,
    centers,
    groups,
    y,
    expit,
    np,
    t,
    roc_auc_score,
    average_precision_score,
)
from sklearn.metrics import roc_curve

ARCH = Path(os.environ["JEV_PHYSICAL_CACHE"])
STRONG = ["prior", "ABMIL", "fullvar", "fv50", "weighted", "oct"]
CODE = hashlib.sha256(
    b"".join(
        p.read_bytes()
        for p in sorted(Path(".").glob("*.py"))
        if p.name
        in [
            "predictive_search.py",
            "predictive_encoder.py",
            "predictive_decomposition.py",
            "predictive_evidence.py",
            "predictive_cache.py",
            "interval_marginalization.py",
            "conditional_energy.py",
            "context_masking.py",
        ]
    )
).hexdigest()


def baseline(c, h, m, seed):
    with np.load(f"private/data/{c}_{h}.npz") as f:
        te = f["te"]
        prior = f["b"][te]
        if m == "prior":
            return te, prior
        if m == "oct":
            return te, f["oct"][SEEDS.index(seed)]
    with np.load(ARCH / f"{c}_{h}_{seed}_{m}.npz") as d:
        np.testing.assert_array_equal(te, d["ids"])
        np.testing.assert_allclose(prior, d["prior"], atol=1e-5)
        return te, d["z"]


def metric(te, z):
    p = expit(z.astype(float))
    target = y[te]
    return [
        roc_auc_score(target, p),
        average_precision_score(target, p),
        np.mean((p - target) ** 2),
    ]


def cut(ix, z):
    f, s, a = roc_curve(y[ix], expit(z.astype(float)), drop_intermediate=False)
    return float(a[np.flatnonzero(s >= 0.9)[0]])


def fitted(data, du, c, h, cfg, seed, ep, details=False):
    key = hashlib.sha256(
        json.dumps([CODE, c, h, cfg, seed, ep, details], sort_keys=True).encode()
    ).hexdigest()
    p = R / (key + ".npz")
    if not p.exists():
        res = train(data, du, cfg, seed, ep, h == "outer", details)
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, **res)
        tmp.replace(p)
    with np.load(p) as f:
        assert np.array_equal(f["ids"], data.te) and np.isfinite(f["z"]).all()
        return dict(f)


def rank(rows):
    pool = list(rows)
    out = []
    while pool:
        near = [v for v in pool if v["auc"] >= max(q["auc"] for q in pool) - 0.001]
        best = min(near, key=lambda v: (-v["ap"], v["brier"], -v["worst"], v["params"]))
        out.append(best)
        pool.remove(best)
    return out


def inner(c, du):
    H = [h for h in centers if h != c]
    datasets = {h: Data(c, h) for h in H}
    records = []
    spec = {}

    def run(name, cfg, phase, seeds, epochs):
        measures = []
        cuts = []
        length = []
        params = 0
        seconds = 0.0
        for seed in seeds:
            scores = []
            idx = []
            for h in H:
                if cfg is None:
                    te, z = baseline(c, h, name, seed)
                else:
                    v = fitted(datasets[h], du, c, h, cfg, seed, epochs)
                    te, z = v["ids"], v["z"]
                    params = int(v["params"])
                    length.append(int(v["epochs"]))
                    seconds += float(v["seconds"])
                measures.append(metric(te, z))
                scores.extend(z)
                idx.extend(te)
            cuts.append(cut(np.array(idx), np.array(scores)))
        a = np.array(measures).reshape(len(seeds), 4, 3)
        auc, ap, brier = a.mean((0, 1))
        row = dict(
            center=c,
            phase=phase,
            name=name,
            auc=auc,
            ap=ap,
            brier=brier,
            worst=a.mean(0)[:, 0].min(),
            params=params,
            seconds=seconds,
            budget=epochs,
            nseed=len(seeds),
            **(cfg or {}),
        )
        records.append(row)
        spec[name] = dict(
            config=cfg, threshold=cuts, epochs=int(np.median(length)) if length else 0
        )
        print(c, phase, name, round(auc, 5), flush=True)
        return row

    refs = [run(m, None, "baseline", SEEDS, 0) for m in STRONG]
    search = configs()
    candidates = []
    stale = 0
    best = -1
    for j, q in enumerate(search):
        v = run(f"trial{j}", q, "screen", [17], 4)
        candidates.append(v)
        if v["auc"] > best + 0.001:
            best = v["auc"]
            stale = 0
        else:
            stale += 1
        if stale >= 20:
            break

    def extend(v, phase, seeds, epochs):
        name = v["name"]
        return run(name, spec[name]["config"], phase, seeds, epochs)

    top = [extend(v, "extend", [17], 16) for v in rank(candidates)[:5]]
    final = [extend(v, "confirm", SEEDS, 100) for v in rank(top)[:3]]
    winner = rank(final)[0]["name"]
    strong = rank(refs)[0]["name"]
    selected = (
        winner
        if max(v["auc"] for v in final if v["name"] == winner)
        > max(v["auc"] for v in refs) + 0.001
        else strong
    )
    # Fixed-budget scientific controls, all labels from sources only
    for name, q in controls().items():
        run(name, q, "control", SEEDS, 5)
    pd.DataFrame(records).to_csv(R / f"{c}.csv", index=False)
    lock = dict(
        code=CODE,
        selected=selected,
        challenger=winner,
        strong=strong,
        models={k: spec[k] for k in STRONG + list(controls()) + [winner]},
    )
    tmp = R / f"{c}.tmp"
    tmp.write_text(json.dumps(lock))
    tmp.replace(R / f"{c}.json")


def outer(c, du, worker):
    lock = json.loads((R / f"{c}.json").read_text())
    assert lock["code"] == CODE
    d = Data(c, "outer")
    for j, (name, v) in enumerate(lock["models"].items()):
        if j % 2 != worker or v["config"] is None:
            continue
        for seed in SEEDS:
            fitted(d, du, c, "outer", v["config"], seed, v["epochs"], True)
        print(c, "external", name, flush=True)


if __name__ == "__main__":
    t.backends.cuda.matmul.allow_tf32 = True
    worker = int(sys.argv[2])
    du = masks()
    if sys.argv[1] == "inner":
        for j, c in enumerate(centers):
            if j % 2 == worker:
                inner(c, du)
    else:
        assert all((R / f"{c}.json").exists() for c in centers)
        for c in centers:
            outer(c, du, worker)
