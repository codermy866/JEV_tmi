from study import *
from spatial import METHODS

p = Path("private/spatial_full")
df = pd.read_csv(p / "detail.csv")
df.groupby(["center", "method", "setting"]).mean(numeric_only=True).drop(
    columns="seed"
).to_csv(p / "by_center.csv")
lag = pd.concat([pd.read_csv(f) for f in p.glob("lag_*.csv") if f.stem[4:] in centers])
lag.groupby(["label", "lag"]).train_distance.agg(["mean", "min", "max"]).to_csv(
    p / "distance_curve.csv"
)
rng = np.random.default_rng(543)
sets = ["full120", "uniform36", "random36", "gap36", "block36"]
ms = ["weighted", "ABMIL", "swap", "adjswap", "weightedvar", "shuffled"]
labels = ["mae", "flip", "sens", "spec", "brier"]
boot = []
gaps = []
for c in centers:
    Y = y[groups == c]
    n = len(Y)
    U = []
    for j in (1, 0):
        i = Y == j
        N = i.sum()
        u = np.zeros((2000, n))
        u[:, i] = rng.multinomial(N, np.ones(N) / N, 2000)
        U.append(u)
    W = (U[0] + U[1]) / n
    for_method = []
    for m in ms:
        a = []
        g = []
        for seed in (17, 29, 43):
            with np.load(p / f"private_{c}_{seed}_{m}.npz") as f:
                full = f["full120"]
                h = full >= 0.5
                a1 = []
                for k in sets:
                    r = f[k]
                    q = r >= 0.5
                    a1.append(
                        np.array(
                            [
                                abs(r - full).mean(0),
                                (q != h).mean(0),
                                q.mean(0),
                                (~q).mean(0),
                                ((r - Y) ** 2).mean(0),
                            ]
                        )
                    )
                a.append(a1)
                g.append(
                    [
                        np.mean(
                            abs(
                                f["delta"][
                                    :,
                                    :,
                                    sum(range(12 - l, 11)) : sum(range(11 - l, 11)),
                                ]
                            ),
                            (1, 2),
                        )
                        for l in range(1, 11)
                    ]
                )
        v = np.mean(a, 0)
        for_method.append(
            np.stack(
                [
                    v[:, j] @ w.T
                    for j, w in enumerate(
                        [W, W, U[0] / Y.sum(), U[1] / (n - Y.sum()), W]
                    )
                ],
                1,
            )
        )
        for i, x in enumerate(np.mean(g, 0)):
            gaps.append(
                dict(
                    center=c,
                    method=m,
                    length=i + 1,
                    abs_delta=x.mean(),
                    positive=x[Y == 1].mean(),
                    negative=x[Y == 0].mean(),
                )
            )
    boot.append(for_method)
pd.DataFrame(gaps).to_csv(p / "interval_effect.csv", index=False)
D = np.mean(boot, 0)
S = df.groupby(["method", "setting"]).mean(numeric_only=True)
rows = []
for j, m in enumerate(ms[1:], 1):
    for i, k in enumerate(sets):
        for l, v in enumerate(labels):
            lo, hi = np.quantile(D[0, i, l] - D[j, i, l], [0.025, 0.975])
            rows.append(
                dict(
                    setting=k,
                    ref=m,
                    metric=v,
                    delta=S.loc[("weighted", k), v] - S.loc[(m, k), v],
                    lo=lo,
                    hi=hi,
                )
            )
pd.DataFrame(rows).to_csv(p / "extra_paired.csv", index=False)
