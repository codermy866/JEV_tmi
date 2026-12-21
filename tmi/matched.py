"""Post-hoc controls matched on the observed resource use, without using test labels to allocate."""

from attention import (
    trace,
    calibrate,
    ordering,
    SEEDS,
    np,
    pd,
    y,
    centers,
    groups,
    unique,
    expit,
    cin3,
)
from metrics import stats, auc, bootstrap, auc_draws, losses
import metrics
from concurrent.futures import ProcessPoolExecutor


def replay(c):
    out = {}
    with np.load(f"private/att_{c}.npz") as f:
        for name in [
            "balanced_dual0.05",
            "balanced_k10",
            "balanced_decision",
            "random_dual0.05",
            "balanced_probability",
            "balanced_k3",
        ]:
            out[name] = f[name][:4]
    for r, seed in enumerate(SEEDS):
        cut, _ = calibrate(c, "balanced")
        for j in range(10):
            rep = 10 * r + j
            ids, z, w, v = trace(c, "outer", seed, j, "balanced")
            adaptive = out["balanced_dual0.05"][3, rep].astype(int)
            rng = np.random.default_rng(seed + 9000 + j)
            ix = (
                ordering(len(y), seed + 1000 * j)[ids]
                .transpose(0, 2, 1)
                .reshape(len(ids), 120)
            )
            for name, count in [
                ("fixed33", np.full(len(ids), 33)),
                ("shuffled_budget", rng.permutation(adaptive)),
            ]:
                if name == "fixed33":

                    def partial(a):
                        return np.take_along_axis(a, ix[:, :33], axis=1).sum(1)

                    score = partial(w * v) / partial(w)
                else:
                    score = z[count // 12 - 1, np.arange(len(ids))]
                a = np.stack([score, z[-1], np.full(len(ids), cut), count])
                out.setdefault(name, np.zeros((4, 30, len(ids))))[:, rep] = a
    return c, out


def compute(name):
    z, full, cut, frames = all_results[name]
    p = expit(z)
    agree = (z >= cut) == (full >= cut)
    error = abs(p - expit(full))
    measures = {
        "frames": frames,
        "agreement": agree,
        "mae": error,
        "within": error <= 0.05,
        "nll": losses(y, p),
        "brier": (p - y) ** 2,
        "flagged": z >= cut,
    }
    records = []
    for center, idx in [
        ("pooled", np.ones(len(y), bool)),
        ("unique", unique),
        *[(c, groups == c) for c in centers],
    ]:
        row = dict(name=name, center=center)
        for key, a in measures.items():
            row[key] = a[:, idx].mean()
        perf = pd.DataFrame(
            [
                stats(y[idx], q[idx], cin3[idx], score[idx] >= threshold[idx])
                for q, score, threshold in zip(p, z, cut)
            ]
        ).mean()
        row.update(perf.to_dict())
        row["macro_auc"] = np.mean(
            [
                auc(y[m], q[m])
                for q in p
                for m in [idx & (groups == c) for c in centers]
                if m.any()
            ]
        )
        records.append(row)
    d = {k: metrics.weights @ v.mean(0) / len(y) for k, v in measures.items()}
    d["macro_auc"] = np.mean([auc_draws(q) for q in p], axis=0)
    return records, d


if __name__ == "__main__":
    all_results = {}
    with ProcessPoolExecutor(5) as pool:
        for c, items in pool.map(replay, centers):
            for name, value in items.items():
                all_results.setdefault(name, np.zeros((4, 30, len(y))))[
                    :, :, groups == c
                ] = value
    metrics.weights = bootstrap()
    records = []
    draws = {}
    with ProcessPoolExecutor(7) as pool:
        for name, (r, d) in zip(all_results, pool.map(compute, all_results)):
            records += r
            draws[name] = d
    pd.DataFrame(records).to_csv("matched.csv", index=False)
    rows = []
    target = "balanced_dual0.05"
    for ref in ["none", *draws]:
        row = dict(ref=ref)
        for key, value in draws[target].items():
            diff = value if ref == "none" else value - draws[ref][key]
            row[key + "_lo"], row[key + "_hi"] = np.quantile(diff, [0.025, 0.975])
        rows.append(row)
    pd.DataFrame(rows).to_csv("matched_intervals.csv", index=False)
