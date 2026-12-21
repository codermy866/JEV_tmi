from study import (
    inputs,
    fit_lr,
    ordering,
    centers,
    SEEDS,
    y,
    groups,
    np,
    pd,
    ProcessPoolExecutor,
    project,
    simulate,
    unique,
)
from scipy.stats import multivariate_normal


def fit(scores, tr, centered):
    pars = []
    for label in [0, 1]:
        ids = tr[y[tr] == label]
        data = scores[ids].copy()
        if centered:
            for c in np.unique(groups[tr]):
                data[groups[ids] == c] -= (
                    scores[tr[groups[tr] == c]].mean() - scores[tr].mean()
                )
        noise = data.var(2, ddof=1).mean()
        site = max(data.mean(2).var(1, ddof=1).mean() - noise / 10, 1e-6)
        person = max(data.mean((1, 2)).var(ddof=1) - site / 12 - noise / 120, 1e-6)
        pars.append([data.mean(), site, noise, person])
    return np.array(pars)


def check(pars, pool, history):
    ids = np.repeat(np.arange(12), 10)
    for count in (1, 12, 30, 120):
        order = np.arange(120).reshape(12, 10).T.ravel()[:count]
        ix = ids[order]
        sample = pool[0].ravel()[order]
        ll = []
        for mu, tau, noise, person in pars:
            cov = person + tau * (ix[:, None] == ix) + noise * np.eye(count)
            ll.append(
                multivariate_normal.logpdf(sample, mean=np.full(count, mu), cov=cov)
            )
        from study import B

        np.testing.assert_allclose(
            history[0, np.where(B == count)[0][0], 0], ll[1] - ll[0], atol=1e-7
        )


def run(job):
    outer, held = job
    tr, te, x, h = inputs(outer, held)
    scores = project(h, tr)
    base = fit_lr(x, tr, te)
    pars = fit(scores, tr, False)
    result = {}
    if held == "outer":
        z = scores[te[unique[te]]]
        diag = []
        for k in range(1, 11):
            # Random subset mean MSE about the observed 10-frame mean.
            var = z.var(2, ddof=1).mean()
            observed = []
            for rep in range(60):
                perm = np.random.default_rng(rep).permuted(z, axis=2)
                observed.append(((perm[:, :, :k].mean(2) - z.mean(2)) ** 2).mean())
            diag.append(
                dict(
                    center=outer,
                    k=k,
                    observed=np.mean(observed),
                    finite_population=var * (1 / k - 0.1),
                    within=var,
                    between=z.mean(2).var(1, ddof=1).mean(),
                )
            )
        pd.DataFrame(diag).to_csv(f"private/diag_{outer}.csv", index=False)
        pd.DataFrame(pars, columns=["mu", "site", "noise", "patient"]).assign(
            center=outer, label=[0, 1]
        ).to_csv(f"private/params_{outer}.csv", index=False)
    for seed in SEEDS if held == "outer" else [71]:
        order = ordering(len(y), seed)[te]
        pool = np.take_along_axis(
            scores[te].reshape(len(te), 120), order.reshape(len(te), 120), axis=1
        ).reshape(-1, 12, 10)
        for name, action in [
            ("hier", "adaptive"),
            ("hier_cover", "coverage"),
            ("hier_MI", "information"),
            ("hier_center", "adaptive"),
            ("hier_repeat", "repeat"),
            ("hier_random", "random"),
            ("duplicate", "adaptive"),
            ("corrupt", "adaptive"),
            ("scramble", "adaptive"),
        ]:
            parameters = fit(scores, tr, True) if name == "hier_center" else pars
            obs = pool
            rng = np.random.default_rng(seed)
            if name == "duplicate":
                obs = np.repeat(pool[:, :, :1], 10, axis=2)
            if name == "corrupt":
                obs = pool + rng.normal(size=pool.shape) * np.sqrt(pars[:, 2].mean())
            if name == "scramble":
                obs = pool[rng.permutation(len(te))]
            result[f"{name}_{seed}"] = simulate(obs, base, parameters, action, seed)
        if held == "outer":
            check(pars, pool, result[f"hier_cover_{seed}"])
        np.testing.assert_allclose(
            result[f"hier_{seed}"][0, -1],
            result[f"hier_cover_{seed}"][0, -1],
            atol=1e-7,
        )
    np.savez_compressed(f"private/h_{outer}_{held}.npz", test=te, **result)
    print(outer, held, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as workers:
        list(
            workers.map(
                run, [(o, h) for o in centers for h in [*centers, "outer"] if o != h]
            )
        )
