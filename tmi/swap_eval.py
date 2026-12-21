from study import *
from sklearn.metrics import roc_auc_score, average_precision_score

records = []
store = {}
methods = [
    "CK",
    "old8D",
    "mean",
    "ABMIL",
    "mask",
    "AEM",
    "latent",
    "FP",
    "variance",
    "shuffle",
    "swap",
    "swapRandom",
    "random",
    "global",
    "weight",
    "value",
]
for c in centers:
    d = np.load(f"preview/private_{c}.npz")
    idx = groups == c
    Y = y[idx]
    for seed in (17, 29, 43):
        for m in methods:
            if m not in methods[:2]:
                folder = "swap" if m in methods[-6:] else "gpu"
                f = np.load(f"{folder}/private_{c}_{m}_{seed}.npz")
            for k in (120, 36, 48, 72):
                perf = {}
                if m == "CK":
                    p = expit(d["offset"][idx])[None]
                elif m == "old8D":
                    import torch as T

                    gen = T.Generator(device="cuda").manual_seed(934)
                    a = T.rand(
                        (20 if k < 120 else 1),
                        len(Y),
                        12,
                        10,
                        device="cuda",
                        generator=gen,
                    )
                    gen.manual_seed(934)
                    ix = np.stack(
                        [
                            T.rand(len(Y), 12, 10, device="cuda", generator=gen)
                            .argsort(2)[:, :, : k // 12]
                            .cpu()
                            .numpy()
                            for j in range(len(a))
                        ]
                    )
                    w, v = [
                        np.take_along_axis(
                            d[key][idx].reshape(1, len(Y), 12, 10), ix, 3
                        )
                        for key in ["w", "v"]
                    ]
                    p = expit((w * v).sum((2, 3)) / w.sum((2, 3)))
                else:
                    p = f[f"p{k}"]
                    perf = dict(
                        ms=float(f[f"ms{k}"]),
                        train_s=float(f["seconds"]),
                        params=int(f["params"]),
                        peak_MiB=float(f["peak"]),
                    )
                if k == 120:
                    full = p
                store[c, m, seed, k] = p
                r = p >= 0.5
                from scipy.special import logit

                oct_logit = logit(np.clip(p, 1e-7, 1 - 1e-7)) - d["offset"][idx]
                records.append(
                    dict(
                        center=c,
                        method=m,
                        seed=seed,
                        frames=k,
                        auc=np.mean([roc_auc_score(Y, q) for q in p]),
                        ap=np.mean([average_precision_score(Y, q) for q in p]),
                        brier=((p - Y) ** 2).mean(),
                        nll=-np.log(np.where(Y, p, 1 - p).clip(1e-7)).mean(),
                        sens=r[:, Y == 1].mean(),
                        spec=1 - r[:, Y == 0].mean(),
                        mae_self=abs(p - full).mean(),
                        flip_self=(r != (full >= 0.5)).mean(),
                        draw_sd=p.std(0).mean(),
                        oct_sd=oct_logit.std(1).mean(),
                        oct_auc=np.mean([roc_auc_score(Y, q) for q in oct_logit])
                        if m != "CK"
                        else 0.5,
                        **perf,
                    )
                )
df = pd.DataFrame(records)
df.to_csv("swap/detail.csv", index=False)
for name, cols in [
    ("summary", ["frames", "method"]),
    ("centers", ["center", "frames", "method"]),
]:
    g = df.drop(columns="seed").groupby(cols).mean(numeric_only=True)
    g.to_csv("swap/" + name + ".csv")
    if name == "summary":
        print(g.loc[[36, 120], ["auc", "ap", "brier", "mae_self", "ms"]])
# paired AUC per seed and draw via case-control comparison
rows2 = []
rng = np.random.default_rng(543)
for k in [36, 120]:
    draws = {}
    for c in centers:
        Y = y[groups == c]
        P = sum(Y)
        N = len(Y) - P
        u = rng.multinomial(P, np.ones(P) / P, 2000) / P
        v = rng.multinomial(N, np.ones(N) / N, 2000) / N
        for m in methods:
            q = np.concatenate([store[c, m, s, k] for s in (17, 29, 43)])
            diff = q[:, Y == 1, None] - q[:, None, Y == 0]
            draws[c, m] = ((u @ ((diff > 0) + 0.5 * (diff == 0)).mean(0)) * v).sum(1)
    for m in methods:
        for ref in [
            "ABMIL",
            "old8D",
            "CK",
            "variance",
            "shuffle",
            "swapRandom",
            "global",
            "random",
            "value",
            "weight",
        ]:
            z = np.mean([draws[c, m] - draws[c, ref] for c in centers], 0)
            a = df[df.frames == k].groupby(["method", "center"]).auc.mean()
            delta = a[m] - a[ref]
            rows2.append(
                dict(
                    frames=k,
                    method=m,
                    ref=ref,
                    delta=delta.mean(),
                    lo=np.quantile(z, 0.025),
                    hi=np.quantile(z, 0.975),
                    wins=(delta > 0).sum(),
                )
            )
pd.DataFrame(rows2).to_csv("swap/paired.csv", index=False)
