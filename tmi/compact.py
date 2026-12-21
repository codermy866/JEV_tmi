from predictive_jev import *
from study import pd, expit
from time import perf_counter as clock
from sklearn.metrics import roc_auc_score, average_precision_score


def run(job):
    c, seed = job
    d = np.load(out / f"private_{c}.npz")
    head = Bag("ABMIL")
    head.load_state_dict(torch.load(out / f"private_{c}.pt", weights_only=True))
    head.requires_grad_(False)
    t = float(d["t"])
    h = torch.tensor(d["h"].reshape(-1, 10, 8)).float()
    b = torch.tensor(d["offset"]).float().repeat_interleave(12)
    a = evidence(head, h, b, t)
    assert np.allclose(a[:, :, 1], d["w"].reshape(-1, 10), atol=1e-4)
    total = a.reshape(N, 120, 2).sum(1)
    z = (total[:, 0] / total[:, 1]).repeat_interleave(12)
    B = total[:, 1].repeat_interleave(12)
    tr = np.flatnonzero(np.repeat(groups != c, 12))
    te = np.flatnonzero(np.repeat(groups == c, 12))
    Y = y[groups == c].astype(bool)
    full = total[groups == c].numpy().astype(float)
    p0 = expit(t + full[:, 0] / full[:, 1])

    def cen(x):
        return x - x.mean(1, keepdim=True)

    def pair(x):
        return x[:, 9] - x[:, 0]

    def line(x):
        return (x[:, 0] + x[:, 9])[:, None] / 2 + pair(x)[:, None] * torch.linspace(
            -7 / 18, 7 / 18, 8
        )[None, :, None]

    target = a[:, 1:9]

    def fit(signal):
        x = pair(signal)[tr]
        r = signal[tr, 1:9] - signal[tr][:, [0, 9]].mean(1, keepdim=True)
        sl = ((x - x.mean(0))[:, None] * r).sum(0) / ((x - x.mean(0)) ** 2).sum(0)
        return sl, r.mean(0) - x.mean(0) * sl

    sl, off = fit(a)

    def simple(x):
        return x[:, [0, 9]].mean(1, keepdim=True) + off + pair(x)[:, None] * sl

    q = cen(line(a[tr])).reshape(-1, 2)
    r = cen(target[tr]).reshape(-1, 2)
    power = (q * r).sum(0) / q.square().sum(0)
    matrix = torch.linalg.lstsq(q, r).solution

    # linear calibration of the scalar score along the patient ratio direction
    def score(v, i):
        return (v[:, :, 0] - z[i, None] * v[:, :, 1]) / B[i, None]

    sq = score(cen(line(a[tr])), tr)
    alpha = (sq * score(cen(target[tr]), tr)).sum() / sq.square().sum()
    rng = np.random.default_rng(984)
    idx = rng.random((40, len(te), 8)).argsort(2)
    paired = {}
    rows = []
    eng = []
    mech = []
    for name in [
        "constant",
        "linear",
        "interpolate",
        "power",
        "recal",
        "score_scale",
        "latent",
        "direct",
        "ratio",
    ]:
        torch.manual_seed(seed)
        gen = np.random.default_rng(seed)
        net = None
        start = clock()

        def infer(i):
            if name == "constant":
                return torch.zeros_like(target[i]), None
            if name == "linear":
                return simple(a[i]), None
            if name == "interpolate":
                return line(a[i]), None
            if name == "power":
                return line(a[i]) * power, None
            if name == "recal":
                return line(a[i]) @ matrix, None
            if name == "score_scale":
                return line(a[i]) * alpha, None
            g = net(torch.cat([h[i, 0], h[i, 9], b[i, None]], 1))[:, :, None]
            x = a if name == "direct" else h
            pred = (x[i, 0] + x[i, 9])[:, None] / 2 + g * (x[i, 9] - x[i, 0])[:, None]
            if name == "direct":
                return pred, None
            return evidence(head, pred, b[i], t), pred

        if name in ["latent", "direct", "ratio"]:
            net = nn.Sequential(nn.Linear(17, 24), nn.Tanh(), nn.Linear(24, 8))
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
            for epoch in range(20):
                for i in np.array_split(gen.permutation(tr), 20):
                    pred, hp = infer(i)
                    if name == "latent":
                        loss = (hp - h[i, 1:9]).square().mean()
                    else:
                        loss = cen(score(target[i] - pred, i)).square().mean() * 1e4
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
        train = clock() - start
        with torch.no_grad():
            pred, hp = infer(te)
            timings = []
            for j in range(55):
                st = clock()
                infer(te[:384])
                timings.append((clock() - st) * 1000 / 32)
        params = sum(p.numel() for p in net.parameters()) if net else 0
        eng.append(
            dict(
                method=name,
                center=c,
                seed=seed,
                neural_params=params,
                neural_bytes=params * 4,
                neural_train_s=train if net else 0,
                aux_ms_p50=np.median(timings[5:]),
                aux_ms_p95=np.percentile(timings[5:], 95),
            )
        )
        res = target[te] - pred
        v = score(res, te).var(1).reshape(-1, 12).sum(1).numpy()
        mech.append(
            dict(
                method=name,
                seed=seed,
                center=c,
                score_var=v.mean(),
                e_var=res[:, :, 0].var(1).mean().item(),
                weight_var=res[:, :, 1].var(1).mean().item(),
                latent_mse=(hp - h[te, 1:9]).square().mean().item()
                if hp is not None
                else np.nan,
            )
        )
        rem = res.numpy().astype(float)
        for k in [1, 2, 4, 8]:
            err = 8 * (
                rem[np.arange(len(te))[None, :, None], idx[:, :, :k]].mean(2)
                - rem.mean(1)
            )
            sums = full + err.reshape(40, len(Y), 12, 2).sum(2)
            assert sums[:, :, 1].min() > 0
            p = expit(t + sums[:, :, 0] / sums[:, :, 1])
            l = p - p0
            u = abs(l)
            cls = sums[:, :, 0] >= 0
            dis = cls != (full[:, 0] >= 0)
            paired[name, k] = u.mean(0)
            if k == 8:
                assert u.max() < 1e-9
            rows.append(
                dict(
                    center=c,
                    n=len(Y),
                    method=name,
                    seed=seed,
                    frames=24 + 12 * k,
                    save_fraction=1 - (2 + k) / 10,
                    mae=u.mean(),
                    rmse=np.sqrt((l * l).mean()),
                    bias=l.mean(),
                    p95=np.percentile(u, 95),
                    flip=dis.mean(),
                    joint=(dis | (u > 0.05)).mean(),
                    auc=np.mean(
                        [roc_auc_score(Y, x) for x in p[: (1 if k == 8 else 40)]]
                    ),
                    ap=np.mean(
                        [
                            average_precision_score(Y, x)
                            for x in p[: (1 if k == 8 else 40)]
                        ]
                    ),
                    sensitivity=cls[:, Y].mean(),
                    specificity=1 - cls[:, ~Y].mean(),
                    brier=((p - Y) ** 2).mean(),
                    added_fn=(dis[:, Y] & ~cls[:, Y]).mean(),
                    delta_var=(64 * (1 / k - 1 / 8) * v).mean(),
                    logit_mse=(
                        (sums[:, :, 0] / sums[:, :, 1] - full[:, 0] / full[:, 1]) ** 2
                    ).mean(),
                )
            )
    return rows, eng, mech, paired


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(run, [(c, s) for c in centers for s in [17, 29, 43]]))
    for j, key in enumerate(["results", "cost", "mechanism"]):
        pd.DataFrame([r for item in results for r in item[j]]).to_csv(
            "compact/" + key + ".csv", index=False
        )
    rng = np.random.default_rng(823)
    effects = []
    for k in [1, 2, 4]:
        for m in [x for x, budget in results[0][3] if budget == k and x != "ratio"]:
            boot = []
            point = []
            for j, c in enumerate(centers):
                diff = np.mean(
                    [a[3]["ratio", k] - a[3][m, k] for a in results[j * 3 : j * 3 + 3]],
                    0,
                )
                boot.append(rng.choice(diff, (3000, len(diff))).mean(1))
                point.append(diff.mean())
            lo, hi = np.percentile(np.mean(boot, 0), [2.5, 97.5])
            effects.append(
                dict(
                    reference=m,
                    frames=24 + 12 * k,
                    ratio_minus_ref_mae=np.mean(point),
                    lo=lo,
                    hi=hi,
                    centers_won=sum(x < 0 for x in point),
                )
            )
    pd.DataFrame(effects).to_csv("compact/RQ2_pair.csv", index=False)
