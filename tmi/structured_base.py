import os, sys, time, hashlib
from pathlib import Path
import torch as T
from torch import nn
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from study import (
    np,
    pd,
    centers,
    groups,
    y,
    stage,
    clinical,
    joblib,
    inputs,
    fit_lr,
    StandardScaler,
    expit,
)
from phys_global import BASE
from jev_interval import Net, Scan, penalty, pool, F
from sklearn.metrics import roc_auc_score

P = Path("private/models")
P.mkdir(exist_ok=True)
D = Path("results/structured")
D.mkdir(parents=True, exist_ok=True)
SEEDS = [17, 29, 43]
OLD = Path(os.environ["JEV_PHYSICAL_CACHE"])
REF = Path(os.environ.get("JEV_VIEW_CACHE", "../../coverage_1222/tmi/private/views"))


def device():
    T.backends.cuda.matmul.allow_tf32 = True
    print(
        time.ctime(),
        os.getpid(),
        T.cuda.get_device_name(),
        os.getenv("CUDA_VISIBLE_DEVICES"),
        flush=True,
    )


def loadX():
    return T.tensor(np.load(BASE / "frame_hidden.npy"), device="cuda")


def split(X, c, h):
    tr, te, cov, _ = inputs(c, h)
    assert not set(te) & set(tr) and not (groups[tr] == c).any()
    b = fit_lr(cov, tr, np.arange(len(y)))
    bi = b.copy()
    part = joblib.load(stage(200) / "private/fold_features" / c / (h + ".joblib"))
    pre = part["anchor"]["prior"]["preprocess"]
    for train, val in StratifiedKFold(5, shuffle=True, random_state=416).split(
        tr, y[tr]
    ):
        a, r = tr[train], tr[val]
        xx = clone(pre).fit(clinical.iloc[a]).transform(clinical)
        if hasattr(xx, "toarray"):
            xx = xx.toarray()
        xx = np.column_stack([xx, np.load("private_colpo.npy")])
        xx = StandardScaler().fit(xx[a]).transform(xx)
        b[r] = fit_lr(xx, a, r)
    sd, mu = T.std_mean(X[tr], dim=(0, 1, 2))
    x = ((X - mu) / sd.clamp_min(1e-5)).clamp(-6, 6)
    u = F.normalize(x, dim=-1)
    d = (1 - (u[:, :, 1:] * u[:, :, :-1]).sum(-1)).clamp_min(0)
    edge = (-d / d[tr].median().clamp_min(1e-6)).softmax(-1)
    return (
        tr,
        te,
        x,
        edge,
        *[T.tensor(v, dtype=T.float32, device="cuda") for v in [b, bi, cov]],
    )


def reference(views, tr, te):
    T.manual_seed(17)
    rng = np.random.default_rng(17)
    sd, mu = T.std_mean(views[tr, :, 0], dim=(0, 1))
    x = ((views - mu) / sd.clamp_min(0.001)).clamp(-6, 6)
    net = Net(128).cuda()
    opt = T.optim.AdamW(net.parameters(), lr=0.00012, weight_decay=0.02, fused=True)
    target = T.tensor(y, device="cuda").float()
    for ep in range(20):
        order = rng.permutation(tr)
        for j in range(0, len(tr), 64):
            ix = order[j : j + 64]
            a, v = net(x[ix, :, 0])
            z = (a.softmax(1) * v).sum(1)
            loss = F.binary_cross_entropy_with_logits(z, target[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    with T.no_grad():
        a, _ = net(x)
        delta = a[:, :, 1] - a[:, :, 0]
        delta = delta - delta[tr].mean(0)
        S = delta[tr].double().T @ delta[tr].double() / len(tr)
        S = S * 120 / S.trace()
        assert T.linalg.eigvalsh(S).min() > -1e-8
        return S.cpu().numpy(), delta.cpu().numpy()


def loc(c, h, m, seed):
    return P / f"{c}_{h}_{m}_{seed}.npz"


def save(dest, **d):
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, **d)
    tmp.replace(dest)


def fit(data, c, h, m, seed, extra=None):
    tr, te, x, edge, b, bi, cov = data
    dest = loc(c, h, m, seed)
    if dest.exists():
        with np.load(dest) as d:
            assert np.array_equal(d["ids"], te) and np.isfinite(d["z"]).all()
        return
    T.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hist = m.startswith("old_")
    key = m.removeprefix("old_")
    if hist:
        b = bi
    model = Scan(5120, key).cuda() if extra is None else extra.make(key)
    opt = T.optim.AdamW(model.parameters(), lr=0.00012, weight_decay=0.02, fused=True)
    Y = T.tensor(y, device="cuda", dtype=T.float32)
    t0 = time.monotonic()
    logs = []
    for ep in range(20):
        order = rng.permutation(tr)
        for j in range(0, len(tr), 64):
            ix = order[j : j + 64]
            a, v = model(x[ix])
            w, z = pool(a, v)
            if extra is None:
                loss = F.binary_cross_entropy_with_logits(b[ix] + z, Y[ix])
                reg = penalty(
                    w,
                    v,
                    z,
                    "weighted" if key == "weighted" else "fullvar",
                    edge[ix],
                    None,
                ) * {"ABMIL": 0, "fv50": 5}.get(key, 1)
            else:
                loss, reg = extra.objective(key, ix, w, v, z, Y, a, ep)
            opt.zero_grad(set_to_none=True)
            (loss + reg).backward()
            opt.step()
            logs.append(T.stack([loss.detach(), reg.detach()]))
    model.eval()
    with T.no_grad():
        T.cuda.synchronize()
        runtime = time.monotonic() - t0
        # Forward latency includes head on resident features only.
        start = T.cuda.Event(enable_timing=True)
        end = T.cuda.Event(enable_timing=True)
        xt = x[te]
        model(xt)
        start.record()
        for _ in range(5):
            a, v = model(xt)
            w, z = pool(a, v)
        end.record()
        T.cuda.synchronize()
        out = dict(
            ids=te,
            z=z.cpu().numpy(),
            prior=b[te].cpu().numpy(),
            a=a.cpu().numpy(),
            v=v.cpu().numpy(),
            seconds=runtime,
            ms=start.elapsed_time(end) / 5 / len(te),
            params=sum(q.numel() for q in model.parameters()),
            loss=T.stack(logs).mean(0).cpu().numpy(),
        )
        assert all(np.isfinite(v).all() for v in out.values())
        if hist:
            old = np.load(OLD / f"{c}_{h}_{seed}_{key}.npz")
            np.testing.assert_array_equal(old["ids"], te)
            out["replay_mae"] = float(abs(old["z"] - out["z"] - out["prior"]).mean())
        if extra is not None:
            out.update(extra.diagnostics())
        save(dest, **out)
    print(c, h, m, seed, round(runtime, 2), flush=True)


def main(worker):
    device()
    X = loadX()
    views = np.empty((984, 120, 2, 128), dtype="f")
    for i in range(984):
        with np.load(REF / f"{i}.npz") as f:
            views[i] = f["x"][:, 6:8].astype("f").mean(2)
    views = T.tensor(views, device="cuda")
    for j, (c, h) in enumerate(
        (c, h) for c in centers for h in ["outer", *[v for v in centers if v != c]]
    ):
        if j % 2 != worker:
            continue
        data = split(X, c, h)
        tr, te = data[:2]
        path = P / f"{c}_{h}_reference.npz"
        if not path.exists():
            S, delta = reference(views, tr, te)
            save(
                path,
                S=S,
                delta=delta,
                b=data[4].cpu().numpy(),
                bi=data[5].cpu().numpy(),
            )
        for seed in SEEDS:
            for m in ["ABMIL", "fullvar", "fv50", "weighted"]:
                if h == "outer":
                    fit(data, c, h, "old_" + m, seed)
                fit(data, c, h, m, seed)
        del data


if __name__ == "__main__":
    main(int(sys.argv[1]))
