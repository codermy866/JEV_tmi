"""Post-exploratory finite-population estimation. The estimand is a fixed full-bag logit."""

from study import (
    inputs,
    ordering,
    centers,
    y,
    SEEDS,
    groups,
    np,
    pd,
    ProcessPoolExecutor,
    StandardScaler,
    LogisticRegression,
)

grid = np.array([1, 3, 6, 12, 24, 30, 36, 48, 60, 84, 120])


def allocate(variance):
    # Two of ten frames observed, then guarantee at least one fresh draw per site.
    counts = np.ones(variance.shape, dtype=int)
    index = np.arange(len(counts))
    for b in range(36, 121):
        if b in grid:
            yield b, counts.copy()
        if b < 120:
            gain = variance / (counts * (counts + 1))
            action = np.where(counts < 8, gain, -1).argmax(1)
            counts[index, action] += 1


def estimate(contrib, base, prior):
    size = len(base)
    out = {}
    partial = contrib.transpose(0, 2, 1).reshape(size, 120).cumsum(1)
    full = base + partial[:, -1] / 120
    out["balanced"] = base + partial[:, grid - 1].T / grid[:, None]
    var = contrib[:, :, :2].var(2, ddof=1)
    pilot = contrib[:, :, :2].sum(2)
    rest = contrib[:, :, 2:].cumsum(2)
    for method, v in [
        ("neyman", var),
        ("shrunk", 0.2 * var + 0.8 * prior),
        ("even", np.ones_like(var)),
    ]:
        estimates = []
        naive = []
        for b, n in allocate(v):
            taken = np.take_along_axis(rest, (n - 1)[..., None], axis=2).squeeze(2)
            estimates.append(base + ((pilot + 8 * taken / n) / 10).mean(1))
            naive.append(base + ((pilot + taken) / (n + 2)).mean(1))
            assert (n.sum(1) == b - 24).all()
        out[method] = np.array(estimates)
        out[method + "_naive"] = np.array(naive)
    for a in out.values():
        np.testing.assert_allclose(a[-1], full, atol=1e-7)
    return out


def split(job):
    outer, held = job
    tr, te, x, h = inputs(outer, held)
    avg = h.mean((1, 2))
    norm = StandardScaler().fit(avg[tr])
    features = np.c_[x, norm.transform(avg)]
    model = LogisticRegression(C=0.03, max_iter=1000).fit(features[tr], y[tr])
    w = model.coef_[0, -8:] / norm.scale_
    base = model.intercept_[0] + x[te] @ model.coef_[0, :-8] - norm.mean_ @ w
    score = h @ w
    prior = score[tr].var(2, ddof=1).mean()
    zfull = model.decision_function(features[te])
    result = {}
    for seed in SEEDS if held == "outer" else [71]:
        order = ordering(len(y), seed)[te]
        pool = np.take_along_axis(
            score[te].reshape(len(te), 120), order.reshape(len(te), 120), axis=1
        ).reshape(-1, 12, 10)
        flat = pool.reshape(len(te), 120)
        random = np.random.default_rng(seed + 999).permuted(flat, axis=1)
        for method, sequence in [("random", random), ("repeat", flat)]:
            result[f"{method}_{seed}"] = (
                base + sequence.cumsum(1)[:, grid - 1].T / grid[:, None]
            )
        for name, z in estimate(pool, base, prior).items():
            np.testing.assert_allclose(z[-1], zfull, atol=1e-7)
            result[f"{name}_{seed}"] = z
    if held == "outer":
        var = score[te].var(2, ddof=1)
        theory = []
        for k in range(1, 11):
            mse = (1 / k - 0.1) * var.sum(1) / 144
            theory.append(dict(center=outer, k=k, expected_mse=mse.mean()))
        pd.DataFrame(theory).to_csv(f"private/theory_{outer}.csv", index=False)
    np.savez_compressed(f"private/f_{outer}_{held}.npz", test=te, **result)


def collect():
    estimates = {}
    for o in centers:
        target = np.flatnonzero(groups == o)

        def read(held):
            return dict(np.load(f"private/f_{o}_{held}.npz"))

        sources = [read(c) for c in centers if c != o]
        source = np.hstack([d["balanced_71"] for d in sources])
        src_ids = np.hstack([d["test"] for d in sources])
        cutoff = np.quantile(source[-1, y[src_ids] == 1], 0.05, method="lower")
        # Simultaneous empirical envelope using source held-center trajectories.
        scale = np.sqrt(1 / grid - 1 / 120)

        dest = read("outer")
        for rep, seed in enumerate(SEEDS):
            values = {
                k.rsplit("_", 1)[0]: z
                for k, z in dest.items()
                if k.endswith("_" + str(seed))
            }
            full = values["balanced"][-1]
            for name, z in values.items():
                for b, logits in zip(grid[-len(z) :], z):
                    estimates.setdefault((name, b), np.zeros((4, 3, len(y))))[
                        :, rep, target
                    ] = np.stack(
                        [
                            logits,
                            full,
                            np.full_like(full, cutoff),
                            np.full_like(full, b),
                        ]
                    )
            for q in [0.8, 0.9, 0.95, 0.99]:
                for name in ["sequential", "pointwise", "random_stop", "constant"]:
                    src = source
                    route = "balanced"
                    if name == "random_stop":
                        route = "random"
                        src = np.hstack([d["random_71"] for d in sources])
                    err = np.max(abs(src[:-1] - src[-1]) / scale[:-1, None], axis=0)
                    margin = np.quantile(err, q, method="higher") * scale
                    radius = (
                        margin
                        if name != "pointwise"
                        else np.quantile(
                            abs(source - source[-1]), q, axis=1, method="higher"
                        )
                    )
                    if name == "constant":
                        radius[:-1] = radius[0]
                    z = values[route]
                    idx = (abs(z - cutoff) >= radius[:, None]).argmax(0)
                    stopped = z[idx, np.arange(len(target))]
                    estimates.setdefault(
                        (name, int(q * 100)), np.zeros((4, 3, len(y)))
                    )[:, rep, target] = np.stack(
                        [stopped, full, np.full_like(full, cutoff), grid[idx]]
                    )
    np.savez_compressed(
        "private/finite.npz", **{f"{name}_{k}": v for (name, k), v in estimates.items()}
    )
    pd.concat([pd.read_csv(f"private/theory_{c}.csv") for c in centers]).to_csv(
        "variance.csv", index=False
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        list(
            pool.map(
                split, [(o, h) for o in centers for h in [*centers, "outer"] if o != h]
            )
        )
    collect()
