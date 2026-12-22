"""Fit source folds before unlocking the external phase, with patient-level caches."""

import sys, time, hashlib
import torch as t
from torch.nn import functional as F
from study import inputs, fit_lr, centers, groups, y, np, Path
from cov_model import FOV, METHODS, MIL, SITE

SEEDS = [17, 29, 43]
V = Path("private/views")
P = Path("private/fit")
P.mkdir(exist_ok=True)


def digest():
    return hashlib.sha256(
        b"".join(
            Path(n).read_bytes()
            for n in [
                "cov_math.py",
                "cov_encode.py",
                "cov_model.py",
                "cov_train.py",
                "study.py",
            ]
        )
    ).hexdigest()


CFG = digest()


def cache(c, h, m):
    return P / f"{c}_{h}_{m}.npz"


def ids(c, h):
    return np.flatnonzero(groups == (c if h == "outer" else h))


def load(c, h, m):
    with np.load(cache(c, h, m)) as f:
        assert (
            str(f["cfg"]) == CFG
            and np.array_equal(f["ids"], ids(c, h))
            and np.isfinite(f["z"]).all()
        )
        return dict(f)


def fit(X, m, tr, te, prior, model, teacher=None, epochs=20):
    t.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    device = X.device
    Y = t.tensor(y, device=device, dtype=t.float32)
    B = t.tensor(prior, device=device, dtype=t.float32)
    idx = FOV.get(m, range(5))
    x = X[:, :, list(idx)].flatten(2, 3)
    # estimate moments only on source training patients, chunked for memory
    mu = sq = 0
    for part in np.array_split(tr, min(16, len(tr))):
        block = x[part].float()
        mu = mu + block.mean((0, 1, 2)) * len(part)
        sq = sq + block.square().mean((0, 1, 2)) * len(part)
    mu /= len(tr)
    std = (sq / len(tr) - mu.square()).clamp_min(1e-6).sqrt()
    for j in range(0, len(x), 32):
        x[j : j + 32] = ((x[j : j + 32].float() - mu) / std).clamp(-6, 6).half()

    def init(seed):
        t.manual_seed(seed)
        net = t.nn.Linear(128, 2)
        return t.cat([net.weight.T, net.bias[None]]).detach()

    W = t.nn.Parameter(t.stack([init(seed) for seed in SEEDS]).cuda())
    opt = t.optim.AdamW([W], lr=0.00012, weight_decay=0.02, fused=True)
    if teacher is not None:
        teacher = t.tensor(teacher, device=device)

    def forward(ix, ev=False):
        b = x[ix].flatten(1, 3)

        def proj(w):
            return (t.bmm(b, w[:, :128].half()).float() + w[:, 128:]).reshape(
                -1, 120, x.size(2), 2
            )

        return model(proj(W), m, None if teacher is None else proj(teacher), ev)

    rng = [np.random.default_rng(s) for s in SEEDS]
    alpha = (
        int(m[4:]) / 100 if m in SITE else 0.1 if m in ["region", "sampled"] else 0.0
    )
    for ep in range(epochs):
        order = t.tensor(np.stack([r.permutation(tr) for r in rng]), device=device)
        for ix in order.split(64, 1):
            z, reg, info = forward(ix)
            b = B[ix].flatten()
            target = Y[ix].flatten()
            loss = F.binary_cross_entropy_with_logits(b + z, target)
            if alpha:
                worst = t.where(target.bool(), info["lo"], info["hi"])
                loss = (1 - alpha) * loss + alpha * F.binary_cross_entropy_with_logits(
                    b + worst, target
                )
            opt.zero_grad(set_to_none=True)
            ((loss + reg) * 3).backward()
            opt.step()
    with t.no_grad():
        results = []
        extra = {}
        for chunk in np.array_split(te, (len(te) + 47) // 48):
            ix = t.tensor(chunk, device=device).expand(3, -1)
            z, _, info = forward(ix, True)
            results.append(z.view(3, -1) + B[ix])
            for k, q in info.items():
                u = (
                    q.expand(3, len(chunk))
                    if not q.ndim
                    else q.reshape(3, len(chunk), -1).squeeze(-1)
                )
                extra.setdefault(k, []).append(u)
        out = {k: t.cat(v, 1).cpu().numpy() for k, v in extra.items()}
        out.update(
            cfg=CFG,
            ids=te,
            z=t.cat(results, 1).cpu().numpy(),
            prior=prior[te],
            weight=W.detach().cpu().numpy(),
            seconds=time.monotonic() - start,
            peak_mb=t.cuda.max_memory_allocated() / 1e6,
        )
        assert np.isfinite(out["z"]).all()
    return out


def run(phase, worker):
    t.cuda.set_per_process_memory_fraction(0.39 if worker else 0.85)
    model = MIL("cuda")
    smoke = phase == "smoke"
    count = 20 if smoke else 984
    X = t.empty(count, 120, 10, 9, 128, device="cuda", dtype=t.half)
    enc = hashlib.sha256(
        Path("cov_encode.py").read_bytes() + Path("cov_math.py").read_bytes()
    ).hexdigest()
    for i in range(count):
        with np.load(V / f"{i}.npz") as f:
            assert str(f["cfg"]) == enc
            X[i] = t.tensor(f["x"], device="cuda")
    if smoke:
        w = None
        for m in METHODS:
            o = fit(
                X,
                m,
                np.arange(15),
                np.arange(15, 20),
                np.zeros(len(y)),
                model,
                w if m == "teacher" else None,
                1,
            )
            if m == "coverage":
                w = o["weight"]
            print(m, o["seconds"], o["peak_mb"], flush=True)
        return
    if phase == "outer":
        assert Path("private/lock").read_text() == CFG
    splits = [
        (c, h)
        for c in centers
        for h in (["outer"] if phase == "outer" else [u for u in centers if u != c])
    ]
    for j, (c, h) in enumerate(splits):
        if phase == "inner" and j % 2 != worker:
            continue
        tr, te, cov, _ = inputs(c, h)
        prior = fit_lr(cov, tr, np.arange(len(y)))
        for k, m in enumerate(METHODS):
            if (
                phase == "outer"
                and (k % 2 if m != "teacher" else METHODS.index("coverage") % 2)
                != worker
            ):
                continue
            f = cache(c, h, m)
            if f.exists():
                load(c, h, m)
                continue
            teacher = load(c, h, "coverage")["weight"] if m == "teacher" else None
            out = fit(X, m, tr, te, prior, model, teacher)
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, **out)
            tmp.replace(f)
            print(c, h, m, round(out["seconds"], 2), out["peak_mb"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
