from study import np, pd, centers, groups, y, SEEDS, expit, B, ProcessPoolExecutor
import metrics
from metrics import auc_draws, bootstrap, losses, auc


def compare(job):
    name, b = job
    idx = np.flatnonzero(B == b)[0]
    if name in ["TransMIL", "RRTMIL"]:
        prob = np.zeros((len(SEEDS), len(y)))
        for j, seed in enumerate(SEEDS):
            for c in centers:
                z = np.load(f"private/{name}_{c}_outer_{seed}.npy")
                prob[j, groups == c] = expit(z[idx])
    else:
        prob = metrics.data[name][0][:, idx]
    row = dict(name=name, budget=b)
    row["macro_auc"] = np.mean(
        [auc(y[groups == c], p[groups == c]) for p in prob for c in centers]
    )
    row["nll"] = losses(y, prob).mean()
    draws = dict(
        macro_auc=np.mean([auc_draws(p) for p in prob], 0),
        nll=metrics.weights @ losses(y, prob).mean(0) / len(y),
    )
    return row, draws


if __name__ == "__main__":
    metrics.weights = bootstrap()
    records = []
    models = [
        "CK",
        "mean",
        "ABMIL",
        "SetAttention",
        "DeepSets",
        "RRTMIL",
        "TransMIL",
        "hier",
        "adaptive",
    ]
    jobs = [(m, b) for b in [12, 30, 120] for m in models]
    with ProcessPoolExecutor(6) as pool:
        outputs = dict(zip(jobs, pool.map(compare, jobs)))
    for (m, b), (row, draw) in outputs.items():
        ref, base = outputs["ABMIL", b]
        for key in draw:
            row[key + "_low"], row[key + "_high"] = np.quantile(
                draw[key], [0.025, 0.975]
            )
            row[key + "_vs_ABMIL"] = row[key] - ref[key]
            row[key + "_diff_lo"], row[key + "_diff_hi"] = np.quantile(
                draw[key] - base[key], [0.025, 0.975]
            )
        records.append(row)
    pd.DataFrame(records).to_csv("comparisons.csv", index=False)
