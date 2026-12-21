from metrics import stats, bootstrap, auc_draws, losses
import metrics
from study import np, pd, groups, centers, y, cin3, SEEDS, unique, expit
from concurrent.futures import ProcessPoolExecutor

results = dict(np.load("private/finite.npz"))
metrics.weights = bootstrap()
w = metrics.weights


def evaluate(key):
    z, full, cut, frames = results[key]
    p = expit(z)
    name, budget = key.rsplit("_", 1)
    pred = z >= cut
    agree = pred == (full >= cut)
    records = []
    for subset, mask in [("full", np.ones(len(y), bool)), ("unique", unique)]:
        for center in ["pooled", *centers]:
            ix = mask if center == "pooled" else mask & (groups == center)
            for j, seed in enumerate(SEEDS):
                error = z[j, ix] - full[j, ix]
                scores = stats(y[ix], p[j, ix], cin3[ix], pred[j, ix])
                records.append(
                    dict(
                        name=name,
                        k=int(budget),
                        subset=subset,
                        center=center,
                        seed=seed,
                        mse=np.mean(error**2),
                        bias=error.mean(),
                        mae=np.mean(abs(error)),
                        agreement=agree[j, ix].mean(),
                        frames=frames[j, ix].mean(),
                        p90=np.quantile(frames[j, ix], 0.9),
                        **scores,
                    )
                )
    draws = {}
    for m, a in dict(
        nll=losses(y, p),
        agreement=agree,
        frames=frames,
        mse=(z - full) ** 2,
        sens3=pred[:, cin3 == 1],
        sensitivity=pred[:, y == 1],
    ).items():
        ww = w
        if m == "sens3":
            ww = w[:, cin3 == 1]
        if m == "sensitivity":
            ww = w[:, y == 1]
        draws[m] = (ww @ a.mean(0)) / ww.sum(1).clip(1)
    if int(budget) in [12, 30, 95, 120]:
        draws["macro_auc"] = np.mean([auc_draws(q) for q in p], 0)
    return records, draws


if __name__ == "__main__":
    pairs = []
    records = []
    draws = {}
    with ProcessPoolExecutor(6) as executor:
        for key, (items, dist) in zip(results, executor.map(evaluate, results)):
            records += items
            draws[key] = dist
    frame = pd.DataFrame(records)
    frame.to_csv("finite_seeds.csv", index=False)
    keys = ["subset", "name", "k"]
    table = (
        frame.groupby(keys + ["center"]).mean(numeric_only=True).drop(columns="seed")
    )
    table.to_csv("finite_centers.csv")
    pooled = table.xs("pooled", level="center").copy()
    pooled["macro_auc"] = table.drop("pooled", level="center").groupby(keys).auc.mean()
    pooled.to_csv("finite_summary.csv")
    for a in draws:
        num = a.rsplit("_", 1)[1]
        for b in set(
            [
                "balanced_120",
                "balanced_" + num,
                "random_" + num,
                "random_stop_" + num,
                "pointwise_" + num,
                "constant_" + num,
                "even_" + num,
                "none",
            ]
        ):
            if a == b or b not in [*draws, "none"]:
                continue
            d = dict(name=a, ref=b)
            for metric, value in draws[a].items():
                if b != "none" and metric not in draws[b]:
                    continue
                diff = value if b == "none" else value - draws[b][metric]
                d[metric + "_lo"], d[metric + "_hi"] = np.quantile(diff, [0.025, 0.975])
            pairs.append(d)
    pd.DataFrame(pairs).sort_values(["name", "ref"]).to_csv(
        "finite_intervals.csv", index=False
    )
