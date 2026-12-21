from study import (
    np,
    pd,
    groups,
    centers,
    y,
    cin3,
    B,
    SEEDS,
    unique,
    ProcessPoolExecutor,
)
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
from scipy.special import xlogy
from itertools import product

data = dict(np.load("private/results.npz"))


def auc(target, p):
    m = target.sum()
    return (rankdata(p)[target == 1].sum() - m * (m + 1) / 2) / (m * (len(p) - m))


def losses(target, p):
    return -xlogy(target, p) - xlogy(1 - target, 1 - p)


def stats(target, p, c3, pred):
    pos = target == 1
    bins = np.minimum((p * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=p - target)).sum() / len(p)
    return dict(
        auc=auc(target, p),
        ap=average_precision_score(target, p),
        nll=losses(target, p).mean(),
        brier=np.mean((p - target) ** 2),
        ece=ece,
        sensitivity=pred[pos].mean(),
        specificity=1 - pred[~pos].mean(),
        flagged=pred.mean(),
        cin3_sens=pred[c3 == 1].mean(),
        missed3=(~pred[c3 == 1]).sum(),
        n=len(p),
        positive=pos.sum(),
        known3=np.isfinite(c3).sum(),
        cases3=(c3 == 1).sum(),
    )


def metrics(name):
    records = []
    p, sites, cost, threshold = data[name]
    for subset, mask in [("full", np.ones(len(y), bool)), ("unique", unique)]:
        for center in ["pooled", *centers]:
            ix = mask if center == "pooled" else mask & (groups == center)
            for r, seed in enumerate(SEEDS):
                for k in range(p.shape[1]):
                    prob = p[r, k, ix]
                    scores = stats(y[ix], prob, cin3[ix], prob >= threshold[r, k, ix])
                    records.append(
                        dict(
                            name=name,
                            subset=subset,
                            center=center,
                            seed=seed,
                            budget=B[k] if p.shape[1] > 1 else -1,
                            frames=cost[r, k, ix].mean(),
                            sites=sites[r, k, ix].mean(),
                            **scores,
                        )
                    )
    return records


def bootstrap():
    rng = np.random.default_rng(20261220)
    w = np.zeros((3000, len(y)), dtype=np.float32)
    for c, label in product(centers, [0, 1]):
        ix = np.flatnonzero((groups == c) & (y == label))
        w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), len(w))
    return w


def auc_draws(p):
    out = np.zeros(len(weights))
    for c in centers:
        ix = np.flatnonzero(groups == c)
        ix = ix[np.argsort(p[ix])]
        # Half credit for ties in the sorted cumulative control count.
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(p[ix]))]
        samples = weights[:, ix]
        pos = np.add.reduceat(samples * (y[ix] == 1), starts, axis=1)
        neg = np.add.reduceat(samples * (y[ix] == 0), starts, axis=1)
        out += (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1) / (
            y[ix].sum() * (1 - y[ix]).sum()
        )
    return out / len(centers)


def draws(name):
    p = data[name][0]
    k = 0 if p.shape[1] == 1 else list(B).index(30)
    nll = losses(y, p).mean(0)
    selected = nll[k]
    values = dict(
        macro_auc=np.mean([auc_draws(prob) for prob in p[:, k]], 0),
        nll=weights @ selected / len(y),
        frames=weights @ data[name][2][:, k].mean(0) / len(y),
    )
    if p.shape[1] > 1:
        values["area_nll"] = weights @ np.trapz(nll, B, axis=0) / 120 / len(y)
    return name, values


if __name__ == "__main__":
    weights = bootstrap()
    with ProcessPoolExecutor(7) as pool:
        records = [item for part in pool.map(metrics, data) for item in part]
        draws_by_model = dict(pool.map(draws, data))
    raw = pd.DataFrame(records)
    raw.to_csv("seeds.csv", index=False)
    keys = ["name", "subset", "budget"]
    table = (
        raw.groupby(keys + ["center"])
        .mean(numeric_only=True)
        .drop(columns="seed")
        .reset_index()
    )
    table.to_csv("centers.csv", index=False)
    individual = table[table.center != "pooled"]
    macro = (
        individual.groupby(keys)[["auc", "nll", "ap", "brier"]]
        .mean()
        .add_prefix("macro_")
    )
    summary = table[table.center == "pooled"].set_index(keys).join(macro).reset_index()
    summary.to_csv("summary.csv", index=False)
    points = summary[summary.subset == "full"]
    area = []
    for name, part in points.groupby("name"):
        if len(part) > 1:
            area.append(
                dict(
                    name=name,
                    **{
                        "area_" + m: np.trapz(part[m], part.budget) / 120
                        for m in ["macro_auc", "auc", "nll", "brier", "ap"]
                    },
                )
            )
    area = pd.DataFrame(area).set_index("name")
    area.to_csv("area.csv")
    selected = points[points.budget.isin([30, -1])].set_index("name").join(area)
    paired = []
    for name, ref in product(
        data,
        [
            "CK",
            "coverage",
            "adaptive",
            "hier_cover",
            "hier",
            "mean",
            "ABMIL",
            "hier_confidence",
            "adaptive_confidence",
        ],
    ):
        if name == ref:
            continue
        record = dict(name=name, ref=ref)
        for metric, draw in draws_by_model[name].items():
            if metric not in draws_by_model[ref]:
                continue
            delta = draw - draws_by_model[ref][metric]
            record[metric] = selected.loc[name, metric] - selected.loc[ref, metric]
            record[metric + "_lo"], record[metric + "_hi"] = np.quantile(
                delta, [0.025, 0.975]
            )
        paired.append(record)
    pd.DataFrame(paired).to_csv("paired.csv", index=False)
    selected.sort_values("macro_auc", ascending=False).to_csv("at30_and_stop.csv")
