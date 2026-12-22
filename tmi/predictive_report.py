"""Report locked models only. Bootstrap resamples patients, sharing weights over seeds."""

from predictive_search import (
    CODE,
    baseline,
    cut,
    controls,
    R,
    y,
    expit,
    groups,
    np,
    centers,
    json,
    SEEDS,
    STRONG,
    pd,
    Path,
    hashlib,
)
from phys_eval import stats
from sklearn.metrics import f1_score
from study import stage

OUT = Path("private/aggregate")
OUT.mkdir(exist_ok=True)


def data(c, spec, seed):
    key = hashlib.sha256(
        json.dumps(
            [CODE, c, "outer", spec["config"], seed, spec["epochs"], True],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    with np.load(R / (key + ".npz")) as f:
        np.testing.assert_array_equal(f["ids"], np.flatnonzero(groups == c))
        assert np.isfinite(f["z"]).all()
        if "posterior" in f:
            assert f["posterior"].shape[1:] == (12, 55)
            np.testing.assert_allclose(f["posterior"].sum((1, 2)), 1, atol=1e-5)
        return dict(f)


def report():
    rng = np.random.default_rng(20261222)
    rec = []
    diag = []
    boot = {}
    locks = {}
    elapsed = []
    q = np.load("private/candidate.npy")
    assert len(q) == 984
    search = pd.concat([pd.read_csv(R / f"{c}.csv") for c in centers])
    search.to_csv(OUT / "hyperparameter_search.csv", index=False)
    for c in centers:
        lock = json.loads((R / f"{c}.json").read_text())
        assert lock["code"] == CODE
        from predictive_prune import PR, STAMP

        lock["pruned"] = json.loads((PR / f"{c}.json").read_text())
        assert lock["pruned"]["code"] == STAMP
        with np.load(PR / f"{c}.npz") as pf:
            np.testing.assert_array_equal(pf["ids"], np.flatnonzero(groups == c))
            pruned = pf["z"]
        locks[c] = lock
        ix = np.flatnonzero(groups == c)
        Y = y[ix]
        src = np.flatnonzero(groups != c)
        path = stage(204) / "private/runs" / c
        pale = np.load(path / "G4.npz")["full_logits"]
        a = json.loads((path / "G4_SELECTION.json").read_text())
        assert not a["outer_labels_used"] and np.array_equal(src, a["source_indices"])

        def freq(n):
            return rng.multinomial(n, np.ones(n) / n, 2000) / n

        A, B = freq(int(Y.sum())), freq(int(len(Y) - Y.sum()))
        predictions = {}
        for j, seed in enumerate(SEEDS):
            methods = {}
            cuts = {}
            results = {}
            for m, spec in lock["models"].items():
                name = "challenger" if m == lock["challenger"] else m
                if m in STRONG:
                    z = baseline(c, "outer", m, seed)[1]
                else:
                    o = data(c, spec, seed)
                    z = o["z"]
                    results[name] = o
                    elapsed.append(
                        dict(
                            center=c,
                            seed=seed,
                            method=name,
                            seconds=float(o["seconds"]),
                            epochs=int(o["epochs"]),
                            params=int(o["params"]),
                        )
                    )
                    if name not in ["raw"]:
                        diag.append(
                            dict(
                                center=c,
                                seed=seed,
                                method=name,
                                mse=o["mse"].mean(),
                                **{f"pos_{k + 1}": v for k, v in enumerate(o["mse"])},
                                **{
                                    k: float(o[k])
                                    for k in [
                                        "cos",
                                        "rank",
                                        "pred_var",
                                        "res_mean",
                                        "res_var",
                                        "corr",
                                        "zero_mse",
                                    ]
                                },
                            )
                        )
                methods[name] = z
                cuts[name] = spec["threshold"][j]
            for name, chosen in [
                ("selected", lock["selected"]),
                ("strong", lock["strong"]),
            ]:
                key = "challenger" if chosen == lock["challenger"] else chosen
                methods[name] = methods[key]
                cuts[name] = cuts[key]
            methods["pruned"] = pruned[j]
            cuts["pruned"] = lock["pruned"]["thresholds"][j]
            methods["pale"] = pale[j]
            cuts["pale"] = cut(src, np.array(a["source_seed_logits"])[j])
            methods["jev_candidate"] = q[ix]
            cuts["jev_candidate"] = cut(src, q[src])
            for name, k in [("shuffled", "shuffle"), ("random_state", "swap")]:
                methods[name] = results["core"][k]
                cuts[name] = cuts["core"]
            # diagnostic removal of the additive risk only, no test-time threshold adjustment
            methods["residual_score"] = methods["residual_only"] - methods["prior"]
            cuts["residual_score"] = 0.5
            prior = methods["prior"] >= 0
            for m, z in methods.items():
                p = expit(z.astype(float))
                th = cuts[m]
                assert np.isfinite(p).all()
                pred = p >= 0.5
                predictions.setdefault(m, []).append(p)
                rec.append(
                    dict(
                        center=c,
                        seed=seed,
                        method=m,
                        **stats(Y, p),
                        f1=f1_score(Y, pred, zero_division=0),
                        threshold=th,
                        target_sens=(p[Y == 1] >= th).mean(),
                        target_spec=(p[Y == 0] < th).mean(),
                        corrected=((prior != Y) & (pred == Y)).sum(),
                        introduced=((prior == Y) & (pred != Y)).sum(),
                    )
                )
        for m, values in predictions.items():
            p = np.stack(values)
            delta = p[:, Y == 1, None] - p[:, None, Y == 0]
            boot[c, m] = ((A @ ((delta > 0) + 0.5 * (delta == 0)).mean(0)) * B).sum(1)
    (OUT / "selected_configs.json").write_text(json.dumps(locks, indent=2))
    d = pd.DataFrame(rec)
    assert not d.duplicated(["center", "seed", "method"]).any()
    # no matched-sensitivity estimate for the exploratory score stripped of its prior
    d.loc[d.method == "residual_score", ["target_sens", "target_spec"]] = np.nan
    d.to_csv(OUT / "detail.csv", index=False)
    d[["method", "center", "seed", "threshold", "target_sens", "target_spec"]].to_csv(
        OUT / "thresholds.csv", index=False
    )
    cc = d.drop(columns=["seed", "threshold"]).groupby(["method", "center"]).mean()
    cc.to_csv(OUT / "by_center.csv")
    s = cc.groupby(level=0).mean()
    s["worst_auc"] = cc.auc.groupby(level=0).min()
    counts = d.groupby(["method", "seed"])[["corrected", "introduced"]].sum()
    counts.to_csv(OUT / "correction_summary.csv")
    s[["corrected", "introduced"]] = counts.groupby(level=0).mean()
    s.to_csv(OUT / "summary.csv")
    hist = pd.read_csv("results/physical/summary.csv").set_index("method")
    base = s.loc[STRONG + ["pale", "jev_candidate"]].copy()
    base["previous_macro"] = hist.auc.reindex(base.index)
    base.loc["pale", "previous_macro"] = 0.7928931485302751
    base["difference"] = base.auc - base.previous_macro
    base.to_csv(OUT / "baseline_reproduction.csv")
    pairs = [
        ("core", m)
        for m in list(controls())
        + [
            "prior",
            "shuffled",
            "random_state",
            "fullvar",
            "fv50",
            "weighted",
            "pale",
            "ABMIL",
            "strong",
        ]
        if m != "core"
    ]
    pairs += [
        ("pruned", "strong"),
        ("pruned", "challenger"),
        ("pruned", "fv50"),
        ("pruned", "prior"),
        ("pruned", "core"),
        ("selected", "strong"),
        ("selected", "fv50"),
        ("challenger", "strong"),
        ("challenger", "core"),
        ("challenger", "fullvar"),
        ("challenger", "prior"),
        ("residual_only", "raw"),
        ("fullvar", "ABMIL"),
    ]
    rows = []
    for m, r in pairs:
        diff = np.mean([boot[c, m] - boot[c, r] for c in centers], 0)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(
            dict(
                method=m,
                ref=r,
                delta=s.loc[m, "auc"] - s.loc[r, "auc"],
                lo=lo,
                hi=hi,
                wins=(cc.loc[m].auc > cc.loc[r].auc).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame(diag).to_csv(OUT / "predictive_quality.csv", index=False)
    pd.DataFrame(elapsed).to_csv(OUT / "runtime.csv", index=False)
    for f, names in [
        ("energy_ablation", [m for m in s.index if m.startswith("head_")]),
        (
            "interval_ablation",
            ["shuffled"] + [m for m in s.index if m.startswith("pool_")],
        ),
        ("patient_conditioning", ["unconditioned", "random_state"]),
        (
            "residual_analysis",
            [
                "raw",
                "residual_only",
                "residual_score",
                "no_aux",
                "unconditioned",
                "prior",
            ],
        ),
    ]:
        s.loc[["core"] + names].to_csv(OUT / (f + ".csv"))
    pd.concat([pd.read_csv(PR / f"{c}.csv") for c in centers]).to_csv(
        OUT / "fixed_duration_pruning.csv", index=False
    )
    print("PASS", len(rec), len(search))


if __name__ == "__main__":
    report()
