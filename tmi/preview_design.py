from itertools import combinations
from study import np, pd, centers, groups, y, Path, expit
from metrics import auc, losses

folder = Path("preview")


def predict(pilot, signal, tr):
    """Best linear predictor for within-sequence differences from two pilot values."""
    hidden = np.setdiff1d(np.arange(10), pilot)
    known = signal[:, pilot]
    delta = known[:, 1] - known[:, 0]
    target = signal[:, hidden] - known.mean(1, keepdims=True)
    offset = target[tr].mean(0)
    diff = delta - delta[tr].mean()
    slope = diff[tr] @ target[tr] / (diff[tr] @ diff[tr] + 1e-9)
    residual = target - offset - diff[:, None] * slope
    return residual, hidden


def run(c):
    d = np.load(folder / f"private_{c}.npz")
    w = d["w"].astype(float).reshape(-1, 10)
    e = w * (d["v"].reshape(-1, 10) - d["t"])
    tr = np.repeat(groups != c, 12)
    ids = np.where(groups == c)[0]
    designs = []
    for pilot in combinations(range(10), 2):
        residual, hidden = predict(pilot, e, tr)
        designs.append((residual[tr].var(1).mean(), pilot))
    best = min(designs)[1]
    results = []
    for label, pilot in [("ends", (0, 9)), ("prefix", (0, 1)), ("optimized", best)]:
        residual, hidden = predict(pilot, e, tr)
        rw, _ = predict(pilot, w, tr)
        full = np.stack([a[~tr].reshape(len(ids), 120).sum(1) for a in (e, w)], 1)
        target = expit(d["t"] + full[:, 0] / full[:, 1])
        for method in ["uncorrected_mean", "linear_predictor"]:
            a, b = (
                (e[:, hidden], w[:, hidden])
                if method == "uncorrected_mean"
                else (residual, rw)
            )
            rem = np.stack([a[~tr], b[~tr]], -1)
            order = np.random.default_rng(99).random((20, len(rem), 8)).argsort(2)
            for k in [1, 2, 4]:
                error = 8 * (
                    rem[np.arange(len(rem))[None, :, None], order[:, :, :k]].mean(2)
                    - rem.mean(1)
                )
                sums = full + error.reshape(20, len(ids), 12, 2).sum(2)
                assert (sums[:, :, 1] > 0).all()
                p = expit(d["t"] + sums[:, :, 0] / sums[:, :, 1])
                results.append(
                    dict(
                        center=c,
                        n=len(ids),
                        design=label,
                        method=method,
                        first=pilot[0] + 1,
                        second=pilot[1] + 1,
                        frames=12 * (2 + k),
                        variance=a[~tr].var(1, ddof=1).mean(),
                        mae=abs(p - target).mean(),
                        agreement=((sums[:, :, 0] >= 0) == (full[:, 0] >= 0)).mean(),
                        nll=losses(y[ids], p).mean(),
                        auc=np.mean([auc(y[ids], q) for q in p]),
                    )
                )
    return results


if __name__ == "__main__":
    df = pd.DataFrame([row for c in centers for row in run(c)])
    df.to_csv(folder / "design_folds.csv", index=False)
    records = []
    for (label, m, k), a in df.groupby(["design", "method", "frames"]):
        records.append(
            dict(
                design=label,
                method=m,
                frames=k,
                macro_auc=a.auc.mean(),
                **{
                    key: np.average(a[key], weights=a.n)
                    for key in ["mae", "variance", "agreement", "nll"]
                },
            )
        )
    pd.DataFrame(records).to_csv(folder / "design.csv", index=False)
