"""Aggregate predictions only after all source-only thresholds are available."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, average_precision_score, roc_auc_score


def threshold(out, c, centers, seed, m, groups, y):
    ps = []
    ys = []
    for h in centers:
        if h == c:
            continue
        path = out / f"private_{c}__{h}_{seed}_{m}.npz"
        if not path.exists():
            return np.nan, np.nan, np.nan
        with np.load(path) as f:
            idx = np.flatnonzero(groups == h)
            np.testing.assert_array_equal(f["idx"], idx)
            np.testing.assert_array_equal(f["y"], y[idx])
            ys.extend(f["y"])
            ps.extend(f["full120"][0])
    fp, tp, t = roc_curve(ys, ps, drop_intermediate=False)
    i = np.flatnonzero(tp >= 0.9)[0]
    return t[i], tp[i], 1 - fp[i]


def report(out, centers, seeds, methods):
    from study import groups, y
    from jev_interval import SETTINGS

    rows = []
    thresholds = []
    audits = []
    mat = {}
    rng = np.random.default_rng(543)
    for c in centers:
        ids = np.flatnonzero(groups == c)
        Y = y[ids]
        pos = Y == 1
        neg = ~pos

        def counts(n):
            return rng.multinomial(n, np.ones(n) / n, 2000) / n

        U, V = counts(pos.sum()), counts(neg.sum())
        for m in methods:
            pooled = {}
            for seed in seeds:
                t, ss, sp = threshold(out, c, centers, seed, m, groups, y)
                with np.load(out / f"private_{c}_{seed}_{m}.npz") as f:
                    np.testing.assert_array_equal(f["idx"], ids)
                    np.testing.assert_array_equal(f["y"], Y)
                    full = f["full120"]
                    assert (
                        np.isfinite(full).all()
                        and np.max(abs(full - f["reverse"])) < 1e-5
                    )
                    flags = f["gap_flags"]
                    audits.append(
                        dict(
                            center=c,
                            method=m,
                            seed=seed,
                            discontinuous2=flags.mean(),
                            discontinuous3=flags.any(-1).mean(),
                            no4_mae=abs(full - f["no4"]).mean(),
                            seconds=float(f["seconds"]),
                            peak_mib=float(f["peak"]) / 2**20,
                        )
                    )
                    for setting in SETTINGS:
                        if setting == "prior" and m != "ABMIL":
                            continue
                        name = "prior" if setting == "prior" else m
                        st = "full120" if setting == "prior" else setting
                        p = f[setting]
                        cls = p >= 0.5
                        if name != "prior":
                            thresholds.append(
                                dict(
                                    center=c,
                                    seed=seed,
                                    method=m,
                                    setting=st,
                                    source="inner_LOCO_full120"
                                    if np.isfinite(t)
                                    else "missing",
                                    threshold=t,
                                    source_sens=ss,
                                    source_spec=sp,
                                    sens=(p[:, pos] >= t).mean()
                                    if np.isfinite(t)
                                    else np.nan,
                                    spec=(p[:, neg] < t).mean()
                                    if np.isfinite(t)
                                    else np.nan,
                                )
                            )
                        base = p if name == "prior" else full
                        rows.append(
                            dict(
                                center=c,
                                seed=seed,
                                method=name,
                                setting=st,
                                auc=np.mean([roc_auc_score(Y, q) for q in p]),
                                ap=np.mean([average_precision_score(Y, q) for q in p]),
                                brier=((p - Y) ** 2).mean(),
                                sens=cls[:, pos].mean(),
                                spec=1 - cls[:, neg].mean(),
                                mae=abs(p - base).mean(),
                                flip=(cls != (base >= 0.5)).mean(),
                            )
                        )
                        diff = p[:, pos, None] - p[:, None, neg]
                        key = (name, st)
                        pooled[key] = pooled.get(key, 0) + (
                            (diff > 0) + 0.5 * (diff == 0)
                        ).mean(0) / len(seeds)
            for key, A in pooled.items():
                mat[c, key] = ((U @ A) * V).sum(1)
    df = pd.DataFrame(rows)
    assert len(df) == len(centers) * len(seeds) * (
        len(methods) * (len(SETTINGS) - 1) + 1
    )
    assert np.isfinite(df.select_dtypes("number")).all().all()
    by = df.drop(columns="seed").groupby(["method", "setting", "center"]).mean()
    summary = by.groupby(level=[0, 1]).mean()
    summary["worst_auc"] = by.auc.groupby(level=[0, 1]).min()
    pairs = []

    def compare(m, ref, setting="full120", other="full120"):
        l = (m, setting)
        r = (ref, other)
        delta = by.loc[l].auc - by.loc[r].auc
        z = np.mean([mat[c, l] - mat[c, r] for c in centers], axis=0)
        pairs.append(
            dict(
                method=m,
                setting=setting,
                ref=ref,
                ref_setting=other,
                delta=delta.mean(),
                lo=np.quantile(z, 0.025),
                hi=np.quantile(z, 0.975),
                wins=(delta > 0).sum(),
            )
        )

    for ref in [*methods, "prior"]:
        if ref != "calibrated":
            compare("calibrated", ref)
    for ref in ["single_random", "random_interval"]:
        compare("interval", ref)
    for m in methods:
        for st in SETTINGS:
            if st not in ("prior", "full120"):
                compare(m, m, other=st)
    for st in ["random36", "shuffle", "blocks"]:
        for ref in ["fullvar", "interval", "single_random", "train_shuffle"]:
            compare("calibrated", ref, st, st)
    for file, data in [
        ("detail", df),
        ("by_center", by.reset_index()),
        ("summary", summary.reset_index()),
        ("paired", pd.DataFrame(pairs)),
        ("thresholds", pd.DataFrame(thresholds)),
        ("robustness", summary.reset_index().query("setting!='full120'")),
        ("audit", pd.DataFrame(audits)),
    ]:
        tmp = out / (file + ".tmp")
        data.to_csv(tmp, index=False)
        tmp.replace(out / (file + ".csv"))
    print("Verified all outer cases and settings", len(df), flush=True)
