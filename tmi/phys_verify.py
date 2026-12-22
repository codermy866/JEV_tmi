"""Independent checks of aggregate metrics and cache alignment, no patient exports."""

from sklearn.metrics import roc_auc_score

from phys_eval import LOCAL, METHODS, D, L, P, centers, expit, groups, np, pd, seeds, y


def verify():
    d = pd.read_csv(D / "detail.csv").set_index(["center", "method", "seed"])
    assert len(d) == 405 and d.index.is_unique
    assert (d.source_sens >= 0.9).all()
    effects = []
    for c in centers:
        for h in ["outer", *[j for j in centers if j != c]]:
            ids = np.flatnonzero(groups == (c if h == "outer" else h))
            for seed in seeds:
                base = None
                for m in METHODS + LOCAL:
                    folder = P if m in METHODS else L
                    with np.load(folder / f"{c}_{h}_{seed}_{m}.npz") as f:
                        np.testing.assert_array_equal(f["ids"], ids)
                        if base is None:
                            base = f["prior"]
                        np.testing.assert_array_equal(base, f["prior"])
                        assert np.isfinite(f["z"]).all()
                        if h != "outer":
                            continue
                        auc = roc_auc_score(y[ids], expit(f["z"].astype(float)))
                        assert abs(auc - d.loc[(c, m, seed), "auc"]) < 1e-10
                        if m == "neighbor":
                            a, b = f["coeff"]
                            entry = dict(
                                center=c, seed=seed, support_coef=a, change_coef=b
                            )
                            if seed == 17:
                                v, s, change, confidence = np.moveaxis(
                                    f["regions"].astype(float), -1, 0
                                )
                                assert (
                                    v.shape == (len(ids), 12, 10, 16)
                                    and np.isfinite([v, s, change, confidence]).all()
                                )
                                np.testing.assert_allclose(
                                    change, abs(v - s), atol=0.01, rtol=0.005
                                )
                                entry.update(
                                    mean_abs_evidence=abs(v).mean(),
                                    mean_abs_support=abs(s).mean(),
                                    mean_change=change.mean(),
                                    confidence=confidence.mean(),
                                    mean_abs_correction=abs(
                                        confidence * (a * s + b * change)
                                    ).mean(),
                                )
                            effects.append(entry)
    e = pd.DataFrame(effects)
    e.groupby("center").mean().drop(columns="seed").to_csv(D / "support_effects.csv")
    s = pd.read_csv(D / "summary.csv").set_index("method")
    a = d.groupby(["method", "center"]).auc.mean().unstack()
    np.testing.assert_allclose(a.mean(axis=1), s.auc)
    np.testing.assert_allclose(a.min(axis=1), s.worst_auc)
    for r in pd.read_csv(D / "paired.csv").itertuples():
        if r.ref in s.index:
            assert abs(r.delta - s.loc[r.method, "auc"] + s.loc[r.ref, "auc"]) < 1e-10
    print(
        "PASS nested splits, shared priors, finite predictions, AUROC, regional signals and paired point estimates"
    )


if __name__ == "__main__":
    verify()
