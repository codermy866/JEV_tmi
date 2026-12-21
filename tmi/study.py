"""Source-fitted sequential reading of JEV frames. Run from this directory."""

import sys

sys.path.insert(0, "..")
from benchmark import (
    rows,
    keys,
    clinical,
    y,
    groups,
    centers,
    stage,
    json,
    joblib,
    np,
    pd as pd,
    expit,
    LogisticRegression,
    StandardScaler,
    Path,
)
from concurrent.futures import ProcessPoolExecutor


B = np.array([0, 1, 3, 6, 12, 24, 30, 60, 120])
SEEDS = (17, 29, 43)
unique = np.load(stage(204) / "private/P1_UNIQUE_COMMON_ELIGIBLE.npy").astype(bool)
cin3 = np.array([r["cin3"] for r in rows], float)


def colposcopy():
    index = json.loads((stage(196) / "private/CACHE_INDEX.json").read_text())
    values = []
    for key in keys:
        with np.load(index[key]["path"]) as f:
            values.append(float(f["only_k"][0]))
    np.save("private_colpo.npy", values)


def inputs(outer, held):
    part = joblib.load(
        stage(200) / "private/fold_features" / outer / (held + ".joblib")
    )
    tr = np.flatnonzero((groups != outer) & (groups != held))
    te = np.flatnonzero(groups == (outer if held == "outer" else held))
    assert part["valid"].all() and part["repair"]["version"] == "FR1"
    for ids in [
        part["train"],
        part["projection"]["training_patients"],
        part["anchor"]["train"],
    ]:
        np.testing.assert_array_equal(ids, tr)
    clinical_x = part["anchor"]["prior"]["preprocess"].transform(clinical)
    if hasattr(clinical_x, "toarray"):
        clinical_x = clinical_x.toarray()
    x = np.column_stack([clinical_x, np.load("private_colpo.npy")])
    x = StandardScaler().fit(x[tr]).transform(x)
    h = part["h"]
    h = (h - h[tr].mean((0, 1, 2))) / h[tr].std((0, 1, 2)).clip(0.001)
    return tr, te, x, h


def ordering(n, seed):
    rng = np.random.default_rng(seed)
    site = rng.random((n, 12)).argsort(1)
    frame = rng.random((n, 12, 10)).argsort(2)
    return site[..., None] * 10 + frame


def project(h, tr):
    # Estimate a scalar diagnostic direction from within-center contrasts.
    means = h[tr].mean((1, 2))
    differences = []
    for c in np.unique(groups[tr]):
        subset = groups[tr] == c
        differences.append(
            means[subset & (y[tr] == 1)].mean(0) - means[subset & (y[tr] == 0)].mean(0)
        )
    direction = np.mean(differences, 0)
    direction /= np.linalg.norm(direction).clip(1e-10)
    return h @ direction


def parameters(scores, tr, mode):
    pars = []
    for label in (0, 1):
        data = scores[tr[y[tr] == label]]
        noise = data.var(2, ddof=1).mean()
        shared = max(data.mean(2).var() - noise / 10, 1e-5)
        pars.append([data.mean(), shared, noise])
    params = np.array(pars)
    if mode == "independent":
        params[:, 2] += params[:, 1]
        params[:, 1] = 0
    if mode == "common_variance":
        params[:, 1:] = params[:, 1:].mean(0)
    if mode == "no_mean":
        params[:, 0] = params[:, 0].mean()
    return params


def forecast(pars, n, total):
    if pars.shape[1] == 4:
        mu, tau, noise, patient = pars.T[:, :, None, None]
        denom = noise + n * tau
        variance = 1 / (1 / patient + (n / denom).sum(2, keepdims=True))
        shift = variance * ((total - n * mu) / denom).sum(2, keepdims=True)
        mean = (noise * (mu + shift) + tau * total) / denom
        return mean, noise * (1 + tau / denom) + (noise / denom) ** 2 * variance
    mu, tau, noise = pars.T[:, :, None, None]
    denom = noise + n * tau
    return (noise * mu + tau * total) / denom, noise * (1 + tau / denom)


def separation(mean, var):
    pooled = var.mean(0)
    affinity = (var.prod(0) ** 0.25 / np.sqrt(pooled)) * np.exp(
        -((mean[1] - mean[0]) ** 2) / (8 * pooled)
    )
    return (1 - affinity).clip(0, 1)


nodes, weights = np.polynomial.hermite.hermgauss(9)


def information(mean, var, prior):
    # Conditional information assuming two Gaussian predictive distributions.
    result = np.zeros_like(mean[0])
    for j, p in enumerate([1 - prior, prior]):
        x = mean[j][..., None] + np.sqrt(2 * var[j][..., None]) * nodes
        ratio = (
            nodes**2
            - 0.5 * np.log(var[1 - j] / var[j])[..., None]
            - (x - mean[1 - j][..., None]) ** 2 / (2 * var[1 - j][..., None])
        )
        result -= (
            p
            * (
                np.logaddexp(np.log(p)[..., None], np.log1p(-p)[..., None] + ratio)
                @ weights
            )
            / np.sqrt(np.pi)
        )
    return result


def simulate(pool, base, pars, policy, seed):
    size = len(pool)
    ids = np.arange(size)
    n = np.zeros((size, 12), int)
    total = np.zeros_like(n, dtype=float)
    rng = np.random.default_rng(seed + 500)
    logratio = np.zeros(size)
    history = []
    for t in range(121):
        mean, var = forecast(pars, n, total)
        score = separation(mean, var)
        score[n == 10] = -1
        if t in B:
            history.append(
                np.stack([logratio.copy(), (n > 0).sum(1), score.max(1).clip(0)])
            )
        if t == 120:
            break
        if policy == "coverage":
            action = n.argmin(1)
        elif policy == "repeat":
            action = (n < 10).argmax(1)
        elif policy == "random":
            action = (
                np.cumsum(10 - n, axis=1) <= rng.integers(120 - t, size=(size, 1))
            ).sum(1)
        elif policy == "information":
            p = expit(base + logratio).clip(1e-6, 1 - 1e-6)[:, None]
            action = np.where(n < 10, information(mean, var, p), -np.inf).argmax(1)
        elif policy == "uncertainty":
            local = (total - n * pars[:, 0].mean()) / np.maximum(n, 1)
            action = np.where(n < 10, -np.abs(local), -np.inf).argmax(1)
        elif policy == "diversity":
            distance = np.abs(
                total / np.maximum(n, 1) - total.sum(1, keepdims=True) / max(t, 1)
            )
            action = np.where(n == 10, -1, np.where(n == 0, np.inf, distance)).argmax(1)
        elif policy == "entropy":
            action = np.where(n < 10, var.mean(0), -np.inf).argmax(1)
        else:
            action = score.argmax(1)
        obs = pool[ids, action, n[ids, action]]
        m = mean[:, ids, action]
        v = var[:, ids, action]
        ll = -0.5 * (np.log(v) + (obs - m) ** 2 / v)
        logratio += ll[1] - ll[0]
        n[ids, action] += 1
        total[ids, action] += obs
    assert (n == 10).all()
    return np.stack(history, axis=1)


def fit_lr(x, tr, te, c=0.03):
    model = LogisticRegression(C=c, max_iter=1000).fit(x[tr], y[tr])
    return model.decision_function(x[te])


def run_split(outer, held):
    tr, te, x, h = inputs(outer, held)
    scores = project(h, tr)
    base = fit_lr(x, tr, te)
    result = {}
    for name, features in [("CK", x), ("clinical", x[:, :-1]), ("colpo", x[:, -1:])]:
        result[name] = np.broadcast_to(fit_lr(features, tr, te), (len(B), len(te)))
    for seed in SEEDS if held == "outer" else [71]:
        order = ordering(len(y), seed)
        pool = np.take_along_axis(
            scores.reshape(len(y), 120), order.reshape(len(y), 120), axis=1
        ).reshape(-1, 12, 10)
        for policy in [
            "coverage",
            "repeat",
            "random",
            "adaptive",
            "entropy",
            "uncertainty",
            "diversity",
            "information",
            "independent",
            "common_variance",
            "no_mean",
            "shuffled",
        ]:
            params = parameters(scores, tr, policy)
            observed = pool[te]
            if policy == "shuffled":
                perm = np.random.default_rng(seed + 42).permutation(120)
                observed = observed.reshape(len(te), 120)[:, perm].reshape(-1, 12, 10)
            result[f"{policy}_{seed}"] = simulate(observed, base, params, policy, seed)
        np.testing.assert_allclose(
            result[f"coverage_{seed}"][0, -1],
            result[f"adaptive_{seed}"][0, -1],
            atol=1e-8,
        )
        seq = order.transpose(0, 2, 1).reshape(len(y), 120)
        ordered = h.reshape(len(y), 120, 8)[np.arange(len(y))[:, None], seq]
        for name in [
            "mean",
            "stats",
            "max",
            "oct",
            "late",
            "fixed3",
            "fixed6",
            "fixed10",
        ]:
            values = [
                base
                if name != "oct"
                else np.full(len(te), np.log(y[tr].mean() / (1 - y[tr].mean())))
            ]
            for b in B[1:]:
                block = ordered[:, :b]
                if name.startswith("fixed"):
                    sites = max(int(name[5:]), int(np.ceil(b / 10)))
                    slots = (
                        order[:, :sites].transpose(0, 2, 1).reshape(len(y), -1)[:, :b]
                    )
                    block = h.reshape(len(y), 120, 8)[np.arange(len(y))[:, None], slots]
                visual = block.mean(1)
                if name == "max":
                    visual = block.max(1)
                if name == "stats":
                    visual = np.c_[visual, block.std(1)]
                visual = StandardScaler().fit(visual[tr]).transform(visual)
                if name in ("oct", "late"):
                    z = fit_lr(visual, tr, te)
                    if name == "late":
                        z = 0.5 * (base + z)
                else:
                    z = fit_lr(np.c_[x, visual], tr, te)
                values.append(z)
            result[f"{name}_{seed}"] = np.stack(values)
    np.savez_compressed(f"private/{outer}_{held}.npz", test=te, **result)
    print(outer, held, "done", flush=True)


if __name__ == "__main__":
    Path("private").mkdir(exist_ok=True, mode=0o700)
    if not Path("private_colpo.npy").exists():
        colposcopy()
    jobs = [(o, h) for o in centers for h in [*centers, "outer"] if o != h]
    with ProcessPoolExecutor(8) as executor:
        list(executor.map(run_split, *zip(*jobs)))
