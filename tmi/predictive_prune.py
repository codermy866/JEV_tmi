"""Fixed-duration source comparisons after search, no reselection on external metrics."""

from predictive_search import (
    CODE,
    STRONG,
    SEEDS,
    Data,
    baseline,
    cut,
    train,
    masks,
    R,
    centers,
    np,
    pd,
    y,
    hashlib,
    json,
    metric,
)
import sys, time
from pathlib import Path

PR = Path("private/prune")
PR.mkdir(exist_ok=True)
STAMP = hashlib.sha256(CODE.encode() + Path(__file__).read_bytes()).hexdigest()


def variants(q):
    score = (
        q["pool"] if q["pool"] in ("mean", "max", "att", "top", "single") else "single"
    )
    raw = dict(signal="raw", predict="mean", lam=0.0, train="joint")
    v = {
        "fixed": q,
        "raw": q | raw,
        "linear": q | dict(head="linear"),
        "single": q | dict(pool=score),
        "simple": q | raw | dict(head="linear", pool=score),
    }
    if q["predict"] == "patient":
        v["no_patient"] = q | dict(predict="jepa")
    return v


def complexity(q):
    return (
        int(q["predict"] == "patient")
        + int(q["signal"] != "raw")
        + int(q["head"] != "linear")
        + int(q["pool"] not in ("mean", "max", "att", "top", "single"))
    )


def trained(c, h, d, du, q, seed, ep):
    key = hashlib.sha256(
        json.dumps([STAMP, c, h, q, seed, ep], sort_keys=True).encode()
    ).hexdigest()
    p = PR / f"{key}.npz"
    if not p.exists():
        out = train(d, du, q, seed, ep, external=True, details=h == "outer")
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, **out)
        tmp.replace(p)
    with np.load(p) as f:
        assert np.array_equal(f["ids"], d.te) and np.isfinite(f["z"]).all()
        return f["ids"], f["z"]


def run(c, du):
    while not (R / f"{c}.json").exists():
        time.sleep(5)
    lock = json.loads((R / f"{c}.json").read_text())
    assert lock["code"] == CODE
    spec = lock["models"][lock["challenger"]]
    ep = spec["epochs"]
    models = variants(spec["config"])
    data = {h: Data(c, h) for h in centers if h != c}
    measures = {}
    thresholds = {}
    for name in list(models) + STRONG:
        scores = []
        thresholds[name] = []
        for seed in SEEDS:
            ids = []
            pred = []
            for h, d in data.items():
                ix, z = (
                    baseline(c, h, name, seed)
                    if name in STRONG
                    else trained(c, h, d, du, models[name], seed, ep)
                )
                scores.append(metric(ix, z))
                ids.extend(ix)
                pred.extend(z)
            thresholds[name].append(cut(np.array(ids), np.array(pred)))
        a = np.array(scores).reshape(3, 4, 3)
        auc, ap, brier = a.mean((0, 1))
        measures[name] = dict(
            center=c,
            method=name,
            epochs=ep if name in models else 0,
            auc=auc,
            ap=ap,
            brier=brier,
            worst=a.mean(0)[:, 0].min(),
        )
        print(c, name, auc, flush=True)
    best = max(v["auc"] for v in measures.values())
    near = [k for k in measures if measures[k]["auc"] >= best - 0.001]
    choice = min(
        near,
        key=lambda k: (
            complexity(models[k]) if k in models else -1,
            -measures[k]["ap"],
            measures[k]["brier"],
            -measures[k]["worst"],
        ),
    )
    pd.DataFrame(measures.values()).to_csv(PR / f"{c}.csv", index=False)
    obj = dict(
        choice=choice,
        config=models.get(choice),
        epochs=ep,
        thresholds=thresholds[choice],
        code=STAMP,
    )
    (PR / f"{c}.json").write_text(json.dumps(obj))
    print("locked", c, choice, flush=True)


def outer(c, du):
    obj = json.loads((PR / f"{c}.json").read_text())
    assert obj["code"] == STAMP
    d = Data(c, "outer")
    v = []
    for seed in SEEDS:
        if obj["choice"] in STRONG:
            ix, z = baseline(c, "outer", obj["choice"], seed)
        else:
            ix, z = trained(c, "outer", d, du, obj["config"], seed, obj["epochs"])
        v.append(z)
    np.savez(PR / f"{c}.npz", ids=ix, z=v)


if __name__ == "__main__":
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    worker = int(sys.argv[1])
    du = masks()
    for c in centers[worker::2]:
        run(c, du)
    while not all((PR / f"{c}.json").exists() for c in centers):
        time.sleep(5)
    for c in centers[worker::2]:
        outer(c, du)
    print("PASS pruning")
