"""Follow-up: simultaneous source error envelopes for stratified attention ratios."""

from study import np, pd, centers, groups, y, SEEDS, ordering, expit, unique, cin3
from metrics import stats, bootstrap, losses, auc
from concurrent.futures import ProcessPoolExecutor

K = np.arange(1, 11)
scale = np.sqrt(1 / K - 0.1)


def trace(outer, held, seed, rep, mode):
    f = np.load(f"private/mil_{outer}_{held}.npz")
    ids = f["test"]
    w = f[f"weight_{seed}"].astype(float)
    v = f[f"value_{seed}"].astype(float)
    order = ordering(len(y), seed + 1000 * rep)[ids]
    idx = order.transpose(0, 2, 1).reshape(len(ids), 120)
    if mode == "random":
        idx = np.random.default_rng(seed + 1000 * rep).permuted(idx, axis=1)
    if mode == "repeat":
        idx = order.reshape(len(ids), 120)

    def cumulative(a):
        return np.take_along_axis(a, idx, axis=1).cumsum(1)[:, 11::12].T

    z = cumulative(w * v) / cumulative(w)
    np.testing.assert_allclose(z[-1], f[f"ABMIL_{seed}"][-1], atol=2e-6)
    return ids, z, w, v


def calibrate(outer, mode):
    src = [trace(outer, h, 71, 0, mode) for h in centers if outer != h]
    labels = y[np.concatenate([a[0] for a in src])]
    z = np.hstack([a[1] for a in src])
    threshold = np.quantile(z[-1, labels == 1], 0.05, method="lower")
    deviations = np.max(abs(z[:-1] - z[-1]) / scale[:-1, None], axis=0)
    return threshold, np.quantile(deviations, 0.95, method="higher") * scale


def experiment(outer):
    out = {}
    theory = []
    for mode in ["balanced", "random", "repeat"]:
        cut, radius = calibrate(outer, mode)
        for r, seed in enumerate(SEEDS):
            for rep in range(10):
                ids, z, w, v = trace(outer, "outer", seed, rep, mode)
                if mode == "balanced" and rep == 0:
                    # Thresholding the ratio is identical to testing the signed contribution mean.
                    signed = w * (v - cut)
                    within = signed.reshape(len(ids), 12, 10).var(2, ddof=1).mean(1)
                    total = signed.var(1, ddof=1)
                    theory.append(
                        dict(
                            center=outer,
                            seed=seed,
                            within=within.mean(),
                            total=total.mean(),
                            expected_mse_ratio=within.mean() / total.mean(),
                        )
                    )
                margin = abs(z - cut) > radius[:, None]
                p = expit(z)
                width = np.maximum(
                    expit(z + radius[:, None]) - p, p - expit(z - radius[:, None])
                )
                routes = {
                    f"k{k}": np.full(len(ids), k - 1) for k in [1, 2, 3, 4, 5, 6, 8, 10]
                }
                routes["decision"] = margin.argmax(0)
                for tol in [0.025, 0.05, 0.1]:
                    routes[f"dual{tol}"] = (margin & (width <= tol)).argmax(0)
                routes["probability"] = (width <= 0.05).argmax(0)
                for name, index in routes.items():
                    j = np.arange(len(ids))
                    selected = z[index, j]
                    item = np.stack(
                        [
                            selected,
                            z[-1],
                            np.full_like(selected, cut),
                            12 * (index + 1),
                            abs(selected - z[-1]) <= radius[index] + 1e-10,
                        ]
                    )
                    out.setdefault(mode + "_" + name, np.zeros((5, 30, len(ids))))[
                        :, 10 * r + rep
                    ] = item
    pd.DataFrame(theory).to_csv(f"private/attention_{outer}.csv", index=False)
    np.savez_compressed(f"private/att_{outer}.npz", **out)


def measure(key):
    z, full, cut, cost, covered = results[key]
    p = expit(z)
    agreement = (z >= cut) == (full >= cut)
    delta = abs(p - expit(full))
    records = []
    for name, ix in [
        ("pooled", np.ones(len(y), bool)),
        ("unique", unique),
        *[(c, groups == c) for c in centers],
    ]:
        for j in range(30):
            row = stats(y[ix], p[j, ix], cin3[ix], z[j, ix] >= cut[j, ix])
            row.update(
                model=key,
                center=name,
                seed=SEEDS[j // 10],
                rep=j % 10,
                frames=cost[j, ix].mean(),
                p90=np.quantile(cost[j, ix], 0.9),
                agreement=agreement[j, ix].mean(),
                mae=delta[j, ix].mean(),
                within_005=(delta[j, ix] <= 0.05).mean(),
                covered=covered[j, ix].mean(),
            )
            if name in ["pooled", "unique"]:
                row["macro_auc"] = np.mean(
                    [auc(y[m], p[j, m]) for m in [ix & (groups == c) for c in centers]]
                )
            records.append(row)
    draws = {}
    for m, a in dict(
        cost=cost,
        agreement=agreement,
        nll=losses(y, p),
        mae=delta,
        within_005=delta <= 0.05,
    ).items():
        draws[m] = weights @ a.mean(0) / len(y)
    return records, draws


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(experiment, centers))
    results = {}
    for c in centers:
        with np.load(f"private/att_{c}.npz") as archive:
            for key, a in archive.items():
                results.setdefault(key, np.zeros((5, 30, len(y))))[
                    :, :, groups == c
                ] = a
    weights = bootstrap()
    draws = {}
    records = []
    with ProcessPoolExecutor(6) as pool:
        for key, (r, d) in zip(results, pool.map(measure, results)):
            records += r
            draws[key] = d
    df = pd.DataFrame(records)
    df.to_csv("attention_runs.csv", index=False)
    df.groupby(["model", "center"]).mean(numeric_only=True).drop(
        columns=["rep", "seed"]
    ).to_csv("attention.csv")
    pd.concat([pd.read_csv(f"private/attention_{c}.csv") for c in centers]).to_csv(
        "attention_theory.csv", index=False
    )
    rows = []
    for key, d in draws.items():
        for ref in [
            "none",
            "balanced_k10",
            "balanced_k1",
            "balanced_k2",
            "balanced_decision",
            "balanced_dual0.05",
            "random_" + key.split("_")[1],
        ]:
            r = dict(model=key, ref=ref)
            for m, a in d.items():
                diff = a if ref == "none" else a - draws[ref][m]
                r[m + "_lo"], r[m + "_hi"] = np.quantile(diff, [0.025, 0.975])
            rows.append(r)
    pd.DataFrame(rows).drop_duplicates().to_csv("attention_intervals.csv", index=False)
