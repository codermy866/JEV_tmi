from attention import trace, calibrate, np, pd, y, centers, SEEDS, ordering, expit, cin3
from metrics import stats
from concurrent.futures import ProcessPoolExecutor


def evaluate(c):
    _, radius = calibrate(c, "balanced")
    src = [trace(c, h, 71, 0, "balanced") for h in centers if h != c]
    labels = y[np.concatenate([item[0] for item in src])]
    logits = np.hstack([item[1] for item in src])[-1]
    cuts = {
        str(q): np.quantile(logits[labels == 1], 1 - q, method="lower")
        for q in [0.8, 0.9, 0.95, 0.975]
    }
    cuts["p0.5"] = 0.0
    records = []
    for seed in SEEDS:
        for rep in range(10):
            ids, z, w, v = trace(c, "outer", seed, rep, "balanced")
            slots = (
                ordering(len(y), seed + 1000 * rep)[ids]
                .transpose(0, 2, 1)
                .reshape(len(ids), 120)[:, :33]
            )
            fixed = np.take_along_axis(w * v, slots, 1).sum(1) / np.take_along_axis(
                w, slots, 1
            ).sum(1)
            p = expit(z)
            width = np.maximum(
                expit(z + radius[:, None]) - p, p - expit(z - radius[:, None])
            )
            for target, cut in cuts.items():
                ok = (abs(z - cut) > radius[:, None]) & (width <= 0.05)
                ok[-1] = True
                stop = ok.argmax(0)
                dual = z[stop, np.arange(len(ids))]
                for name, q, k in [
                    ("dual", dual, (stop + 1).mean() * 12),
                    ("fixed33", fixed, 33),
                    ("full", z[-1], 120),
                ]:
                    labels = y[ids]
                    flag = q >= cut
                    records.append(
                        dict(
                            center=c,
                            seed=seed,
                            rep=rep,
                            target=target,
                            cut=cut,
                            method=name,
                            frames=k,
                            **stats(labels, expit(q), cin3[ids], flag),
                            agreement=(flag == (z[-1] >= cut)).mean(),
                        )
                    )
    return records


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        result = pd.DataFrame([r for part in pool.map(evaluate, centers) for r in part])
    result.groupby(["target", "center", "method"]).mean(numeric_only=True).drop(
        columns=["seed", "rep"]
    ).to_csv("thresholds.csv")
    print(
        result.groupby(["target", "method"])[
            ["frames", "auc", "agreement", "sensitivity", "specificity"]
        ]
        .mean()
        .round(5)
    )
