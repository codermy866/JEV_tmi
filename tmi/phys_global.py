import time

from jev_interval import F, Scan, T, penalty, pool
from study import Path, centers, fit_lr, inputs, json, np, stage, y

P = Path("private/global")
P.mkdir(exist_ok=True)
BASE = stage(196).parent / "197_rime_jev_20261012/private"
METHODS = [
    "ABMIL",
    "fullvar",
    "interval0",
    "calibrated0",
    "interval",
    "calibrated",
    "fv01",
    "fv50",
    "weighted",
]


def test():
    a = T.randn(3, 12, 10, dtype=T.float64)
    v = T.randn_like(a)
    n = T.randint(1, 10, a.shape)
    for i in range(3):
        j = T.arange(120).repeat_interleave(n[i].flatten())
        w = (a[i].flatten() - n[i].log().double().reshape(-1))[j].softmax(0)
        T.testing.assert_close(
            w @ v[i].flatten()[j], pool(a, v)[1][i], atol=2e-7, rtol=0
        )
    print("copy test pass")


def grouping():
    idx = json.loads((BASE / "PACKED_FRAME_INDEX.json").read_text())
    count = []
    for i in range(len(y)):
        seq = [r["cache"] for r in idx[i * 120 : (i + 1) * 120]]
        count.append([seq.count(t) for t in seq])
    return np.array(count)


def fold(c, h, X):
    tr, te, cov, _ = inputs(c, h)
    b = T.tensor(fit_lr(cov, tr, np.arange(len(y))), device="cuda").float()
    Y = T.tensor(y, device="cuda").float()
    sd, mu = T.std_mean(X[tr], (0, 1, 2))
    x = ((X - mu) / sd.clamp_min(1e-5)).clamp(-6, 6)
    u = F.normalize(x, dim=-1)
    d = (1 - (u[:, :, 1:] * u[:, :, :-1]).sum(-1)).clamp_min(0)
    edge = (-d / d[tr].median().clamp_min(1e-6)).softmax(-1)
    del u
    for seed in (17, 29, 43):
        for name in METHODS:
            path = P / f"{c}_{h}_{seed}_{name}.npz"
            if path.exists():
                with np.load(path) as f:
                    assert np.array_equal(f["ids"], te) and np.isfinite(f["z"]).all()
                continue
            T.manual_seed(seed)
            rng = np.random.default_rng(seed)
            m = name.rstrip("0") if name.endswith("0") and name != "fv50" else name
            model = Scan(5120, m).cuda()
            opt = T.optim.AdamW(
                model.parameters(), lr=0.00012, weight_decay=0.02, fused=True
            )
            lam = {
                "ABMIL": 0,
                "interval0": 0,
                "calibrated0": 0,
                "fv01": 0.01,
                "fv50": 0.5,
            }.get(name, 0.1)
            logs = []
            t0 = time.monotonic()
            for ep in range(20):
                stats = []
                for j, ids in enumerate(
                    np.array_split(
                        rng.permutation(tr), [i for i in range(64, len(tr), 64)]
                    )
                ):
                    a, v = model(x[ids])
                    w, z = pool(a, v)
                    loss = F.binary_cross_entropy_with_logits(
                        model.score(a, v) + b[ids], Y[ids]
                    )
                    reg = penalty(
                        w,
                        v,
                        z,
                        "weighted" if name == "weighted" else "fullvar",
                        edge[ids],
                        None,
                    ) * (lam / 0.1)
                    if h == "outer" and not j:
                        # restrict to the shared trunk
                        params = [
                            q
                            for k, q in model.named_parameters()
                            if not k.startswith("head.")
                        ]

                        def shared(t):
                            return T.cat(
                                [
                                    q.flatten()
                                    for q in T.autograd.grad(
                                        t, params, retain_graph=True
                                    )
                                ]
                            )

                        l, r = shared(loss), shared(reg)
                        cos = float(F.cosine_similarity(l, r, dim=0)) if lam else np.nan
                        norms = [float(l.norm()), float(r.norm())]
                    opt.zero_grad(set_to_none=True)
                    (loss + reg).backward()
                    opt.step()
                    stats.append(T.stack([loss.detach(), reg.detach()]))
                if h == "outer":
                    logs.append([*T.stack(stats).mean(0).tolist(), cos, *norms])
            model.eval()
            with T.no_grad():
                a, v = model(x[te])
                w, z = pool(a, v)
                score = model.score(a, v)
                data = dict(
                    ids=te,
                    z=(score + b[te]).cpu().numpy(),
                    prior=b[te].cpu().numpy(),
                    seconds=time.monotonic() - t0,
                )
                assert np.isfinite(data["z"]).all()
                if h == "outer":
                    q = 120 * w * (v - z[:, None, None])
                    gen = T.Generator(device="cuda").manual_seed(714)
                    sh = T.stack(
                        [
                            model.score(
                                a,
                                v,
                                T.rand(a.shape, device="cuda", generator=gen).argsort(
                                    -1
                                ),
                            )
                            + b[te]
                            for _ in range(20)
                        ]
                    )
                    data.update(
                        logs=logs,
                        weights=model.head.weight.detach().cpu().numpy(),
                        shift=(score - z).cpu().numpy(),
                        q=q.cpu().numpy(),
                        sh=sh.cpu().numpy(),
                        a=a.cpu().numpy(),
                        v=v.cpu().numpy(),
                    )
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, **data)
            tmp.replace(path)
            print(c, h, seed, name, round(data["seconds"], 2), flush=True)


if __name__ == "__main__":
    test()
    T.backends.cuda.matmul.allow_tf32 = True
    X = T.tensor(np.load(BASE / "frame_hidden.npy"), device="cuda")
    for h0 in ["outer", "inner"]:
        for c in centers:
            for h in ["outer"] if h0 == "outer" else [i for i in centers if i != c]:
                fold(c, h, X)
