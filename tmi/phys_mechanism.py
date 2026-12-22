from sklearn.metrics import roc_auc_score

from phys_audit import D
from phys_global import METHODS, P, grouping
from study import centers, expit, np, pd, y


def run():
    logs = []
    impact = []
    duplicate = []
    mult = grouping()
    for c in centers:
        for seed in [17, 29, 43]:
            for m in METHODS:
                d = np.load(P / f"{c}_outer_{seed}_{m}.npz")
                ids = d["ids"]
                Y = y[ids]
                info = dict(center=c, seed=seed, method=m)
                for ep, (cls, reg, cos, l, r) in enumerate(d["logs"]):
                    logs.append(
                        dict(
                            **info,
                            epoch=ep + 1,
                            bce=cls,
                            reg=reg,
                            cosine=cos,
                            bce_norm=l,
                            reg_norm=r,
                        )
                    )
                a = d["a"].reshape(-1, 120).astype(float)
                v = d["v"].reshape(-1, 120).astype(float)
                w = np.exp(a - a.max(1, keepdims=True))
                w /= w.sum(1, keepdims=True)
                z = (w * v).sum(1)
                effect = w * (v - z[:, None]) / (1 - w).clip(1e-12)
                q = d["q"]
                sh = d["sh"]
                shift = d["shift"]
                for label in [0, 1]:
                    mask = Y == label
                    e = abs(effect[mask])
                    sub = q[mask]
                    impact.append(
                        dict(
                            **info,
                            label=label,
                            abs_mean=e.mean(),
                            abs_median=np.median(e),
                            abs_p95=np.percentile(e, 95),
                            abs_p99=np.percentile(e, 99),
                            maximum=e.max(1).mean(),
                            within=sub.var(2).mean(),
                            between=sub.mean(2).var(1).mean(),
                            shift_mean=shift[mask].mean(),
                            shift_sd=shift[mask].std(),
                            shuffle_mae=abs(
                                expit(sh[:, mask]) - expit(d["z"][mask])
                            ).mean(),
                            **{
                                f"head{k + 2}": x for k, x in enumerate(d["weights"][0])
                            },
                        )
                    )
                if m not in ["ABMIL", "fullvar", "weighted", "fv01", "fv50"]:
                    continue
                base = z + d["prior"]
                p0 = expit(base)
                auc0 = roc_auc_score(Y, p0)

                def record(test, k, r, delta, before, after):
                    p = expit(base + delta)
                    duplicate.append(
                        dict(
                            **info,
                            test=test,
                            copies=k,
                            trial=r,
                            probability_mae=abs(p - p0).mean(),
                            abs_logit=abs(delta).mean(),
                            max_abs_logit=abs(delta).max(),
                            flip=((p >= 0.5) != (p0 >= 0.5)).mean(),
                            auc=roc_auc_score(Y, p),
                            auc_delta=roc_auc_score(Y, p) - auc0,
                            mass_before=before.mean(),
                            mass_after=after.mean(),
                            changed=int((abs(delta) > 1e-10).sum()),
                        )
                    )

                count = mult[ids]
                raw = w / count
                raw /= raw.sum(1, keepdims=True)
                record(
                    "archive_dedup",
                    0,
                    0,
                    (raw * v).sum(1) - z,
                    (w * (count > 1)).sum(1),
                    (raw * (count > 1)).sum(1),
                )
                rng = np.random.default_rng(917)
                for r in range(21):
                    col = (
                        rng.integers(0, 120, len(ids))
                        if r < 20
                        else abs(effect).argmax(1)
                    )
                    row = np.arange(len(ids))
                    u = w[row, col]
                    val = v[row, col]
                    for k in (1, 2, 4, 8):
                        test = "uniform" if r < 20 else "peak"
                        delta = k * u * (val - z) / (1 + k * u)
                        record(test, k, r, delta, u, u * (1 + k) / (1 + k * u))
                        # Explicit copies, aggregate their attention mass after splitting
                        mass = w.copy()
                        mass[row, col] /= k + 1
                        add = np.repeat(mass[row, col, None], k, axis=1)
                        norm = mass.sum(1) + add.sum(1)
                        result = ((mass * v).sum(1) + add.sum(1) * val) / norm
                        combined = (mass[row, col] + add.sum(1)) / norm
                        assert (
                            abs(result - z).max() < 1e-10
                            and abs(combined - u).max() < 1e-10
                        )
                        record(test + "_corrected", k, r, result - z, u, combined)
    pd.DataFrame(logs).to_csv(D / "gradient_conflict.csv", index=False)
    pd.DataFrame(impact).to_csv(D / "influence_distribution.csv", index=False)
    # Never export individual maximum-influence cases.
    cols = ["center", "seed", "method", "test", "copies"]
    pd.DataFrame(duplicate).groupby(cols).mean().drop(columns="trial").to_csv(
        D / "duplicate_sensitivity.csv"
    )


if __name__ == "__main__":
    run()
