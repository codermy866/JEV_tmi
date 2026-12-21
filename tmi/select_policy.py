from study import np, pd, Path, centers, y, groups, SEEDS, B, expit


def read(outer, held, seed):
    out = {}
    for prefix in ("", "mil_", "h_"):
        with np.load(f"private/{prefix}{outer}_{held}.npz") as f:
            target = np.flatnonzero(groups == (outer if held == "outer" else held))
            np.testing.assert_array_equal(f["test"], target)
            for name in f.files:
                if name in ["CK", "clinical", "colpo"]:
                    out[name] = f[name]
                elif not name.startswith(("weight_", "value_")) and name.endswith(
                    "_" + str(seed)
                ):
                    out[name.rsplit("_", 1)[0]] = f[name]
    return out, target


def loss(z, label):
    return np.logaddexp(0, z) - label * z


def budget(name):
    if name in ["clinical", "colpo", "CK"]:
        return np.zeros(len(B))
    if name.startswith("fixed"):
        return np.minimum(B, np.maximum(int(name[5:]), np.ceil(B / 10)))
    return np.minimum(B, 12)


def render(d, scales, thresholds):
    scores = {}
    for name, v in d.items():
        if v.ndim == 2:
            scores[name] = (v, np.broadcast_to(budget(name)[:, None], v.shape))
            continue
        scale = scales[name]
        scores[name] = (d["CK"] + scale * v[0], v[1])
        if name in ["hier", "adaptive", "coverage", "hier_cover"]:
            scores[name + "_raw"] = (d["CK"] + v[0], v[1])
    scores["hier_noCK"] = (d["hier"][0], d["hier"][1])
    for name in ["hier", "adaptive"]:
        z, sites = scores[name]
        p = expit(z)
        value = 4 * p * (1 - p) * d[name][2]
        for tag, cut in [
            ("stop", thresholds[name]),
            ("confidence", thresholds[name + "_confidence"]),
        ]:
            utility = value if tag == "stop" else 4 * p * (1 - p)
            when = utility <= cut
            when[0] = False
            when[-1] = True
            idx = when.argmax(0)
            ids = np.arange(len(idx))
            scores[name + "_" + tag] = (
                z[idx, ids][None],
                sites[idx, ids][None],
                B[idx][None],
            )
    return scores


def run():
    search = []
    results = {}
    controls = {}
    for outer in centers:
        sources = [read(outer, c, 71) for c in centers if c != outer]
        scales = {}
        for name, value in sources[0][0].items():
            if value.ndim == 2:
                continue
            ref = (
                "hier_cover"
                if name.startswith("hier")
                or name in ["duplicate", "corrupt", "scramble"]
                else "coverage"
            )
            if name in ["independent", "common_variance", "no_mean"]:
                ref = name
            if ref not in scales:
                options = []
                for s in [0, 0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1]:
                    nll = np.mean(
                        [
                            loss(d["CK"] + s * d[ref][0], y[ix])[1:].mean()
                            for d, ix in sources
                        ]
                    )
                    search.append(dict(outer=outer, method=ref, value=s, criterion=nll))
                    options.append((nll, s))
                scales[ref] = min(options)[1]
            scales[name] = scales[ref]
        thresholds = {}
        for name in ["hier", "adaptive"]:
            for conf in [False, True]:
                key = name + ("_confidence" if conf else "")
                grid = (
                    [0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1]
                    if conf
                    else [0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
                )
                options = []
                for cut in grid:
                    costs = []
                    for d, ix in sources:
                        z = d["CK"] + scales[name] * d[name][0]
                        p = expit(z)
                        value = 4 * p * (1 - p) * (1 if conf else d[name][2])
                        stop = value <= cut
                        stop[0] = False
                        stop[-1] = True
                        idx = stop.argmax(0)
                        costs.append(
                            np.mean(
                                loss(z[idx, np.arange(len(ix))], y[ix])
                                + 0.0001 * B[idx]
                            )
                        )
                    search.append(
                        dict(
                            outer=outer,
                            method=key + "_stop",
                            value=cut,
                            criterion=np.mean(costs),
                        )
                    )
                    options.append((np.mean(costs), cut))
                thresholds[key] = min(options)[1]
        controls[outer] = dict(
            adaptive=scales["adaptive"],
            hier=scales["hier"],
            **{"cut_" + k: v for k, v in thresholds.items()},
        )
        source = [(render(d, scales, thresholds), ix) for d, ix in sources]
        for r, seed in enumerate(SEEDS):
            d, te = read(outer, "outer", seed)
            for name, entry in render(d, scales, thresholds).items():
                z, sites = entry[:2]
                cost = (
                    entry[2]
                    if len(entry) == 3
                    else np.broadcast_to(B[:, None], z.shape)
                )
                if name in ["CK", "clinical", "colpo"]:
                    cost = np.zeros_like(z)
                if name not in results:
                    results[name] = np.full((4, len(SEEDS), len(z), len(y)), np.nan)
                dest = results[name][:, r]
                dest[0][:, te] = expit(z)
                dest[1][:, te] = sites
                dest[2][:, te] = cost
                positive = np.hstack(
                    [expit(data[name][0][:, y[ix] == 1]) for data, ix in source]
                )
                dest[3][:, te] = np.quantile(positive, 0.05, axis=1, method="lower")[
                    :, None
                ]
    for name, a in results.items():
        assert np.isfinite(a).all(), name
        assert (a[1] <= a[2]).all()
    np.savez_compressed("private/results.npz", **results)
    pd.DataFrame(search).to_csv("validation.csv", index=False)
    pd.DataFrame(controls).T.to_csv("choices.csv")
    for name in ["diag", "params"]:
        pd.concat(
            [
                pd.read_csv(file)
                for file in sorted(Path("private").glob(name + "_*.csv"))
            ]
        ).to_csv(name + ".csv", index=False)


if __name__ == "__main__":
    run()
