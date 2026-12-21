"""Post-hoc falsification tests on fixed JEV attention trajectories."""

from attention import trace, K, scale
from study import np, pd, groups, centers, SEEDS, ordering, y, cin3, expit, unique
from metrics import bootstrap
from concurrent.futures import ProcessPoolExecutor


def calibrations(center):
    source = [trace(center, c, 71, 0, "balanced") for c in centers if c != center]
    labels = y[np.concatenate([s[0] for s in source])]
    z = np.hstack([s[1] for s in source])
    cut = np.quantile(z[-1, labels == 1], 0.05, method="lower")
    errors = abs(z[:-1] - z[-1])
    radii = {}
    for name, shape in [
        ("finite", scale[:-1]),
        ("iid", 1 / np.sqrt(K[:-1])),
        ("flat", np.ones(9)),
    ]:
        peak = (errors / shape[:, None]).max(0)
        radii[name] = np.r_[np.quantile(peak, 0.95, method="higher") * shape, 0]
    radii["pointwise"] = np.r_[np.quantile(errors, 0.95, axis=1, method="higher"), 0]
    worst = max(
        np.quantile(
            (abs(a[1][:-1] - a[1][-1]) / scale[:-1, None]).max(0), 0.95, method="higher"
        )
        for a in source
    )
    radii["worst_source"] = worst * scale
    return cut, radii


def test_center(center):
    cut, radii = calibrations(center)
    stats = {}
    variance = []
    for seed in SEEDS:
        for rep in range(10):
            ix, z, w, v = trace(center, "outer", seed, rep, "balanced")
            order = ordering(len(y), seed + 1000 * rep)[ix]
            seq = order.transpose(0, 2, 1).reshape(len(ix), 120)
            rnd = np.random.default_rng(seed + 1000 * rep).permuted(seq, axis=1)
            signed = w * (v - cut)
            within = signed.reshape(len(ix), 12, 10).var(2, ddof=1).mean(1)
            for route, idx, var in [
                ("stratified", seq, within),
                ("random", rnd, signed.var(1, ddof=1)),
            ]:
                avg = np.take_along_axis(signed, idx, 1).cumsum(1)[:, 11::12] / (12 * K)
                if route == "stratified":
                    assert np.array_equal(avg >= 0, z.T >= cut)
                measured = ((avg - avg[:, [-1]]) ** 2).mean(0)
                expected = scale**2 * var.mean() / 12
                for k, a, b in zip(K, measured, expected):
                    variance.append(
                        dict(
                            center=center,
                            n=len(ix),
                            method=route,
                            k=k,
                            observed=a,
                            predicted=b,
                        )
                    )
            p = expit(z)
            full = z[-1] >= cut
            near = abs(p[-1] - expit(cut)) <= 0.05
            for name, r in radii.items():
                margin = abs(z - cut) > r[:, None]
                width = np.maximum(expit(z + r[:, None]) - p, p - expit(z - r[:, None]))
                coverage = (abs(z - z[-1]) <= r[:, None] + 1e-10).all(0)
                rules = {name: margin & (width <= 0.05)}
                if name == "finite":
                    rules.update(
                        decision=margin,
                        probability=width <= 0.05,
                        fixed33=margin.copy(),
                    )
                for rule, valid in rules.items():
                    valid[-1] = True
                    k = valid.argmax(0)
                    score = z[k, np.arange(len(ix))]
                    if rule == "fixed33":
                        slots = seq[:, :33]
                        score = np.take_along_axis(w * v, slots, 1).sum(
                            1
                        ) / np.take_along_axis(w, slots, 1).sum(1)
                    pred = score >= cut
                    prob = expit(score)
                    frames = np.full(len(ix), 33) if rule == "fixed33" else 12 * (k + 1)
                    mismatch = pred != full
                    excess = abs(prob - p[-1]) > 0.05
                    if rule == "finite":
                        assert not ((mismatch | excess) & coverage).any()
                    event = dict(
                        frames=frames,
                        mismatch=mismatch,
                        excess=excess,
                        joint_failure=mismatch | excess,
                        path_coverage=coverage,
                        added_fn=full & ~pred & (y[ix] == 1),
                        corrected_fn=~full & pred & (y[ix] == 1),
                        added_fn3=full & ~pred & (cin3[ix] == 1),
                        added_fp=~full & pred & (y[ix] == 0),
                        corrected_fp=full & ~pred & (y[ix] == 0),
                        near=near,
                        near_error=near & mismatch,
                        far_error=~near & mismatch,
                    )
                    stats.setdefault(rule, []).append(np.stack(list(event.values())))
    return (
        ix,
        list(event),
        {key: np.mean(a, axis=0) for key, a in stats.items()},
        variance,
    )


if __name__ == "__main__":
    output = {}
    variance = []
    with ProcessPoolExecutor(5) as pool:
        for ix, cols, part, records in pool.map(test_center, centers):
            variance.extend(records)
            for rule, a in part.items():
                output.setdefault(rule, np.zeros((len(cols), len(y))))[:, ix] = a
    table = (
        pd.DataFrame(variance).groupby(["center", "method", "k"]).mean().reset_index()
    )
    table.to_csv("closure_variance.csv", index=False)
    metrics = []
    for group, mask in [
        ("full", np.ones(len(y), bool)),
        ("unique", unique),
        *[(c, groups == c) for c in centers],
    ]:
        for rule, a in output.items():
            row = dict(zip(cols, a[:, mask].mean(1)))
            row["near_error"] /= row["near"]
            row["far_error"] /= 1 - row["near"]
            for c in [
                "added_fn",
                "corrected_fn",
                "added_fn3",
                "added_fp",
                "corrected_fp",
            ]:
                row[c] *= mask.sum()
            if rule == "fixed33":
                row["path_coverage"] = np.nan
            metrics.append(dict(group=group, rule=rule, n=mask.sum(), **row))
    results = pd.DataFrame(metrics)
    results.to_csv("closure_results.csv", index=False)
    weights = bootstrap()
    rows = []
    for key, a in output.items():
        delta = output["finite"] - a
        for metric in [
            "frames",
            "mismatch",
            "excess",
            "joint_failure",
            "path_coverage",
        ]:
            if key == "fixed33" and metric == "path_coverage":
                continue
            values = delta[cols.index(metric)]
            low, high = np.quantile(weights @ values / len(y), [0.025, 0.975])
            rows.append(
                dict(
                    reference=key,
                    metric=metric,
                    delta=values.mean(),
                    low=low,
                    high=high,
                )
            )
    pd.DataFrame(rows).to_csv("closure_paired.csv", index=False)
    print(results.query("group=='full'").round(6).to_string(index=False))
