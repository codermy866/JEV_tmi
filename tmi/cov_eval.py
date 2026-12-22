"""Lock inner-only choices, then evaluate paired patient predictions."""

import json, os, sys
from sklearn.metrics import roc_curve, roc_auc_score
from phys_eval import stats
from study import np, pd, y, centers, groups, expit, Path
from cov_train import load, CFG, METHODS, SITE, FOV, SEEDS, ids, V
from cov_math import OUT

OLD = Path(os.environ["JEV_PHYSICAL_CACHE"])
HIST = ["ABMIL", "fullvar", "fv50", "weighted"]


def read(c, h, m):
    if m not in HIST + ["prior"]:
        return load(c, h, m)["z"].astype(float)
    a = []
    for seed in SEEDS:
        name = "ABMIL" if m == "prior" else m
        with np.load(OLD / f"{c}_{h}_{seed}_{name}.npz") as f:
            np.testing.assert_array_equal(f["ids"], ids(c, h))
            a.append(f["prior" if m == "prior" else "z"])
    return np.stack(a).astype(float)


allm = HIST + ["prior"] + METHODS


def lock():
    choices = {}
    scores = []
    for c in centers:
        inner = [h for h in centers if h != c]
        val = {}
        threshold = {}
        for m in allm:
            q = [expit(read(c, h, m)) for h in inner]
            val[m] = float(
                np.mean(
                    [
                        roc_auc_score(y[ids(c, h)], v)
                        for h, a in zip(inner, q)
                        for v in a
                    ]
                )
            )
            scores.append(dict(center=c, method=m, inner_auc=val[m]))
            src = np.concatenate([y[ids(c, h)] for h in inner])
            threshold[m] = []
            for a in np.concatenate(q, 1):
                f, t, r = roc_curve(src, a, drop_intermediate=False)
                i = np.flatnonzero(t >= 0.90)[0]
                threshold[m].append([r[i], t[i], 1 - f[i]])
        choices[c] = dict(
            site_selected=max(["coverage"] + SITE, key=val.get),
            view_selected=max(["F01", "F02", "F03", "F04", "F05"], key=val.get),
            threshold=threshold,
        )
    pd.DataFrame(scores).to_csv(OUT / "source_scores.csv", index=False)
    Path("private/choices.json").write_text(json.dumps(choices))
    Path("private/lock").write_text(CFG)
    print(
        "locked",
        [(c, v["view_selected"], v["site_selected"]) for c, v in choices.items()],
    )


def report():
    assert Path("private/lock").read_text() == CFG
    choices = json.loads(Path("private/choices.json").read_text())
    rng = np.random.default_rng(661)
    records = []
    rob = []
    boot = {}
    run = []
    quality = []
    for i, c in enumerate(groups):
        with np.load(V / f"{i}.npz") as f:
            a, b, r = f["quality"].mean(0)
            quality.append(
                dict(
                    center=c,
                    dark=a,
                    bright=b,
                    rim_intensity=r,
                    height=f["box"][:, 0, 3].mean(),
                )
            )
    pd.DataFrame(quality).groupby("center").mean().to_csv(OUT / "image_audit.csv")
    for c in centers:
        Y = y[groups == c]
        ch = choices[c]
        n = int(Y.sum())
        l = len(Y) - n

        def freq(k):
            return rng.multinomial(k, np.ones(k) / k, 2000) / k

        A, B = freq(n), freq(l)
        for m in allm + ["site_selected", "view_selected"]:
            name = ch.get(m, m)
            q = expit(read(c, "outer", name))
            assert np.isfinite(q).all()
            cmp = q[:, Y == 1, None] - q[:, None, Y == 0]
            auc = ((cmp > 0) + 0.5 * (cmp == 0)).mean(0)
            boot[c, m] = ((A @ auc) * B).sum(1)
            for j, seed in enumerate(SEEDS):
                th, se, sp = ch["threshold"][name][j]
                records.append(
                    dict(
                        center=c,
                        seed=seed,
                        method=m,
                        selected=name,
                        **stats(Y, q[j]),
                        threshold=th,
                        source_sens=se,
                        source_spec=sp,
                        matched_sens=(q[j, Y == 1] >= th).mean(),
                        matched_spec=(q[j, Y == 0] < th).mean(),
                        seed_sd=q.std(0).mean(),
                    )
                )
            if m not in METHODS:
                continue
            d = load(c, "outer", name)
            np.testing.assert_allclose(
                d["prior"], read(c, "outer", "prior")[0], atol=1e-5
            )
            run.append(
                dict(
                    center=c,
                    method=m,
                    seconds_three_seeds=float(d["seconds"]),
                    peak_mb=float(d["peak_mb"]),
                )
            )
            if m in FOV:
                continue
            b = d["prior"]
            lo, hi = d["site_min"], d["site_max"]
            pv = expit(d["views"] + b[None, :, None])
            u = pv[:, :, 0]
            tol = abs(expit(d["copy_group"] + b) - u).max()
            assert tol < 1e-5
            row = dict(
                center=c,
                method=m,
                cross_view_variance=pv.var(2).mean(),
                repartition_mae=abs(pv[:, :, 1:] - u[:, :, None]).mean(),
                max_change=abs(pv[:, :, 1:] - u[:, :, None]).max(),
                repartition_flip=(
                    (pv[:, :, 1:] >= 0.5) != (u[:, :, None] >= 0.5)
                ).mean(),
                copy_group_max=tol,
                copy_naive_mae=abs(
                    expit(d["copy_naive"] + b) - expit(d["plain"] + b)
                ).mean(),
                mean_lower_logit=(lo + b).mean(),
                mean_upper_logit=(hi + b).mean(),
                width=(hi - lo).mean(),
                p95_width=np.percentile(hi - lo, 95),
                objective_width=(d["hi"] - d["lo"]).mean(),
                possible_flip=((lo + b < 0) & (hi + b >= 0)).mean(),
            )
            for k in ["linear_rmse", "linear_rms", "actual_rms"]:
                if k in d:
                    row[k] = d[k].mean()
            rob.append(row)
    d = pd.DataFrame(records)
    assert len(d) == 15 * (len(allm) + 2) and d.source_sens.min() >= 0.9
    d.to_csv(OUT / "by_center.csv", index=False)
    d[
        [
            "center",
            "method",
            "seed",
            "selected",
            "threshold",
            "source_sens",
            "source_spec",
            "matched_sens",
            "matched_spec",
        ]
    ].to_csv(OUT / "thresholds.csv", index=False)
    a = (
        d.drop(columns=["seed", "threshold", "selected"])
        .groupby(["method", "center"])
        .mean()
    )
    s = a.groupby(level=0).mean()
    s["worst_auc"] = a.auc.groupby(level=0).min()
    s.to_csv(OUT / "summary.csv")
    f = s.loc[list(FOV)].copy()
    f["views"] = [len(v) for v in FOV.values()]
    f["pixels"] = f.views * 96**2
    f["delta_vs_equal_budget"] = [
        r.auc - s.loc["F01" if r.views == 1 else "F07", "auc"] for _, r in f.iterrows()
    ]
    f.to_csv(OUT / "fov_information_gain.csv")
    pairs = []
    for m, r in (
        [(m, "coverage") for m in METHODS if m not in FOV and m != "coverage"]
        + [(m, "F01") for m in list(FOV)[1:]]
        + [(m, "F07") for m in ["F04", "F05"]]
        + [
            ("F02", "prior"),
            ("coverage", "F04"),
            ("coverage", "prior"),
            ("site_selected", "coverage"),
            ("site_selected", "fv50"),
            ("site_selected", "prior"),
            ("site10", "sampled"),
            ("site10", "region"),
            ("site10", "prediction"),
            ("covariance", "rotation"),
            ("covariance", "diagonal"),
            ("covariance", "prediction"),
            ("view_selected", "F01"),
        ]
    ):
        diff = np.mean([boot[c, m] - boot[c, r] for c in centers], 0)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        pairs.append(
            dict(
                method=m,
                ref=r,
                delta=s.loc[m, "auc"] - s.loc[r, "auc"],
                lo=lo,
                hi=hi,
                wins=(a.loc[m].auc > a.loc[r].auc).sum(),
            )
        )
    pd.DataFrame(pairs).to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame(run).to_csv(OUT / "runtime.csv", index=False)
    r = pd.DataFrame(rob).set_index(["method", "center"])
    r[["linear_rmse", "linear_rms", "actual_rms"]].dropna().to_csv(
        OUT / "covariance_analysis.csv"
    )
    r[["copy_group_max", "copy_naive_mae"]].to_csv(OUT / "duplicate_invariance.csv")
    r[
        [
            "width",
            "p95_width",
            "objective_width",
            "possible_flip",
            "mean_lower_logit",
            "mean_upper_logit",
        ]
    ].to_csv(OUT / "worst_case_bounds.csv")
    r[["repartition_mae", "max_change", "repartition_flip"]].to_csv(
        OUT / "partition_invariance.csv"
    )
    r.groupby(level=0).mean()[
        [
            "cross_view_variance",
            "repartition_mae",
            "repartition_flip",
            "width",
            "possible_flip",
        ]
    ].to_csv(OUT / "repartition_robustness.csv")
    print("PASS", len(d))


if __name__ == "__main__":
    lock() if sys.argv[1] == "lock" else report()
