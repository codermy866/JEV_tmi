from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from phys_audit import D
from phys_global import METHODS, P
from phys_local import LOCAL, L
from study import centers, expit, groups, np, pd, y

seeds = [17, 29, 43]


def load(c, h, m):
    name = m if m != "prior" else "ABMIL"
    folder = P if name in METHODS else L
    tag = "prior" if m == "prior" else "z"
    pred = []
    for seed in seeds:
        with np.load(folder / f"{c}_{h}_{seed}_{name}.npz") as d:
            idx = np.flatnonzero(groups == (c if h == "outer" else h))
            assert np.array_equal(idx, d["ids"]) and np.isfinite(d[tag]).all()
            pred.append(expit(d[tag].astype(float)))
    return np.stack(pred)


def stats(Y, q):
    bins = np.minimum(9, (10 * q).astype(int))
    return dict(
        auc=roc_auc_score(Y, q),
        ap=average_precision_score(Y, q),
        sens=(q[Y == 1] >= 0.5).mean(),
        spec=(q[Y == 0] < 0.5).mean(),
        brier=((q - Y) ** 2).mean(),
        ece=abs(np.bincount(bins, weights=q - Y)).sum() / len(Y),
    )


def run():
    increments = []
    order_gaps = []
    runtime = []
    choices = []
    records = []
    boot = {}
    raw = {}
    sh = []
    rng = np.random.default_rng(202612)
    for c in centers:
        held = [h for h in centers if h != c]
        Y = y[groups == c]
        src = np.concatenate([y[groups == h] for h in held])
        val = {
            m: np.concatenate([load(c, h, m) for h in held], 1)
            for m in METHODS + LOCAL + ["prior"]
        }
        splits = np.cumsum([sum(groups == h) for h in held])[:-1]

        def macro_auc(pred):
            return np.mean(
                [
                    roc_auc_score(u, q)
                    for u, t in zip(
                        np.split(src, splits), np.split(pred, splits, axis=1)
                    )
                    for q in t
                ]
            )

        def choose(names):
            return max(names, key=lambda m: macro_auc(val[m]))

        g = choose(METHODS)
        l = choose(
            [
                m
                for m in LOCAL
                if m not in ["global128", "reverse", "randomscan", "randomregion"]
            ]
        )
        val["source_global"] = val[g]
        val["source_local"] = val[l]
        alpha = max(
            [0, 0.25, 0.5, 0.75, 1],
            key=lambda a: macro_auc((1 - a) * val[g] + a * val[l]),
        )
        val["source_mix"] = (1 - alpha) * val[g] + alpha * val[l]
        choices.append(
            dict(
                center=c,
                global_name=g,
                local_name=l,
                local_weight=alpha,
                global_inner=macro_auc(val[g]),
                local_inner=macro_auc(val[l]),
                blend_inner=macro_auc(val["source_mix"]),
            )
        )
        # No external outcome enters the source selection above.
        test = {m: load(c, "outer", m) for m in METHODS + LOCAL + ["prior"]}
        test.update(
            source_global=test[g],
            source_local=test[l],
            source_mix=(1 - alpha) * test[g] + alpha * test[l],
        )

        def count(n):
            n = int(n)
            return rng.multinomial(n, np.ones(n) / n, 2000) / n

        U, V = count(Y.sum()), count(len(Y) - Y.sum())

        def add(m, qs):
            d = qs[:, Y == 1, None] - qs[:, None, Y == 0]
            mat = ((d > 0) + 0.5 * (d == 0)).mean(0)
            boot[c, m] = ((U @ mat) * V).sum(1)
            raw[c, m] = mat.mean()

        for m, qs in test.items():
            if m in METHODS + LOCAL:
                for seed in seeds:
                    folder = P if m in METHODS else L
                    with np.load(folder / f"{c}_outer_{seed}_{m}.npz") as cache:
                        runtime.append(
                            dict(
                                method=m,
                                center=c,
                                seed=seed,
                                fit_eval_seconds=float(cache["seconds"]),
                            )
                        )
            if m in [
                "neighbor",
                "aligned",
                "fixed",
                "weighted",
                "fullvar",
                "source_mix",
                "source_global",
                "source_local",
                "ABMIL",
            ]:
                gap = qs - test["prior"]
                increments.append(
                    dict(
                        method=m,
                        center=c,
                        prob_mae=abs(gap).mean(),
                        flip=((qs >= 0.5) != (test["prior"] >= 0.5)).mean(),
                        positive_mean=gap[:, Y == 1].mean(),
                        negative_mean=gap[:, Y == 0].mean(),
                    )
                )
            if m in [
                "randomscan",
                "randomregion",
                "reverse",
                "aligned",
                "identity",
                "fixedmatch",
            ]:
                ref = test["neighbor"]
                order_gaps.append(
                    dict(
                        method="neighbor",
                        ref=m,
                        center=c,
                        prob_mae=abs(qs - ref).mean(),
                        flip=((qs >= 0.5) != (ref >= 0.5)).mean(),
                    )
                )
            add(m, qs)
            for j, (seed, q) in enumerate(zip(seeds, qs)):
                fpr, tpr, threshold = roc_curve(src, val[m][j], drop_intermediate=False)
                ix = np.flatnonzero(tpr >= 0.9)[0]
                th = threshold[ix]
                records.append(
                    dict(
                        center=c,
                        seed=seed,
                        method=m,
                        **stats(Y, q),
                        threshold=th,
                        source_sens=tpr[ix],
                        source_spec=1 - fpr[ix],
                        external_sens=(q[Y == 1] >= th).mean(),
                        external_spec=(q[Y == 0] < th).mean(),
                        seed_sd=qs.std(0).mean(),
                        seed_disagreement=(
                            (qs.max(0) >= 0.5) & (qs.min(0) < 0.5)
                        ).mean(),
                    )
                )
        for m in ["interval", "calibrated", "interval0", "calibrated0"]:
            qs = np.concatenate(
                [
                    expit(np.load(P / f"{c}_outer_{seed}_{m}.npz")["sh"].astype(float))
                    for seed in seeds
                ]
            )
            add(m + "_shuffled", qs)
            sh.append(
                dict(
                    center=c, method=m, auc=raw[c, m], shuffled=raw[c, m + "_shuffled"]
                )
            )
    for r in increments:
        c, m = r["center"], r["method"]
        lo, hi = np.percentile(boot[c, m] - boot[c, "prior"], [2.5, 97.5])
        r.update(delta_auc=raw[c, m] - raw[c, "prior"], lo=lo, hi=hi)
    pd.DataFrame(increments).to_csv(D / "prior_contrast.csv", index=False)
    pd.DataFrame(order_gaps).to_csv(D / "support_stability.csv", index=False)
    pd.DataFrame(runtime).groupby("method").fit_eval_seconds.agg(
        ["count", "mean", "std", "min", "max"]
    ).to_csv(D / "timing.csv")
    d = pd.DataFrame(records)
    assert len(d) == 405 and not d.duplicated(["method", "seed", "center"]).any()
    assert (
        d.source_sens.min() >= 0.9
        and np.isfinite(d.select_dtypes("number")).all().all()
    )
    d.to_csv(D / "detail.csv", index=False)
    d[
        [
            "center",
            "seed",
            "method",
            "threshold",
            "source_sens",
            "source_spec",
            "external_sens",
            "external_spec",
        ]
    ].to_csv(D / "thresholds.csv", index=False)
    cc = d.drop(columns=["seed", "threshold"]).groupby(["method", "center"]).mean()
    cc["auc_vs_prior"] = (
        cc.auc - cc.loc["prior"].auc.reindex(cc.index.get_level_values("center")).values
    )
    cc.to_csv(D / "center_complementarity.csv")
    s = cc.groupby(level=0).mean()
    s["worst_auc"] = cc.auc.groupby(level=0).min()
    s.to_csv(D / "summary.csv")
    s.loc[["fullvar", "weighted", "ABMIL"] + LOCAL[:5]].to_csv(
        D / "local_token_comparison.csv"
    )
    s.loc[LOCAL[3:]].to_csv(D / "correspondence_ablation.csv")
    pd.DataFrame(choices).to_csv(D / "selection.csv", index=False)
    pd.DataFrame(sh).to_csv(D / "order_intervention.csv", index=False)
    tests = (
        [(m, "fullvar") for m in test if m != "fullvar"]
        + [
            (m, m + "_shuffled")
            for m in ["interval", "interval0", "calibrated", "calibrated0"]
        ]
        + [
            ("interval0", "ABMIL"),
            ("calibrated0", "ABMIL"),
            ("fullvar", "ABMIL"),
            ("weighted", "prior"),
            ("source_mix", "prior"),
            ("source_mix", "source_global"),
            ("source_local", "source_global"),
            ("tokenmean", "global128"),
            ("attention", "global128"),
            ("attention", "tokenmean"),
            ("aligned", "fixed"),
        ]
        + [("neighbor", m) for m in LOCAL if m != "neighbor"]
    )
    paired = []
    for m, r in tests:
        vals = np.array([raw[c, m] - raw[c, r] for c in centers])
        draw = np.mean([boot[c, m] - boot[c, r] for c in centers], axis=0)
        lo, hi = np.percentile(draw, [2.5, 97.5])
        paired.append(
            dict(
                method=m, ref=r, delta=vals.mean(), lo=lo, hi=hi, wins=(vals > 0).sum()
            )
        )
    pd.DataFrame(paired).drop_duplicates().to_csv(D / "paired.csv", index=False)


if __name__ == "__main__":
    run()
