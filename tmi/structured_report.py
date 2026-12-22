"""Patient-stratified shared bootstrap, finite deletion, and source decisions."""

import json
from pathlib import Path
from scipy.special import softmax
from sklearn.metrics import log_loss
from phys_eval import stats
from structured_screen import (
    D,
    P,
    SEEDS,
    CORE,
    MECH,
    FEATURE,
    I,
    II,
    get,
    metrics,
    np,
    pd,
    centers,
    y,
    groups,
    expit,
    roc_auc_score,
)
from structured_objectives import matrix, DIRECTIONS, COND, T
from structured_interventions import intervention, permutations


def report():
    rng = np.random.default_rng(95)
    rows = []
    flip = []
    perm = []
    boot = {}
    covs = []
    pert = []
    factor = []
    screen = pd.concat([pd.read_csv(P / f"{c}_screen.csv") for c in centers])
    confirm = pd.concat([pd.read_csv(P / f"{c}_confirm.csv") for c in centers])
    for name, df in [("screen", screen), ("confirm", confirm)]:
        df.to_csv(D / f"{name}.csv", index=False)
    screen[screen.method.isin(FEATURE)].to_csv(
        D / "feature_bottleneck.csv", index=False
    )
    for name, methods in [
        ("directional_regularization", DIRECTIONS + ["fv50", "weighted"]),
        ("conditional_learning", COND + ["ABMIL", "oct_mlp"]),
    ]:
        pd.concat(
            [
                a[a.method.isin(methods)].assign(phase=k)
                for k, a in [("screen", screen), ("confirm", confirm)]
            ]
        ).to_csv(D / f"{name}.csv", index=False)
    common = (
        CORE
        + ["old_" + m for m in CORE]
        + MECH
        + [
            "prior",
            "scale",
            "temp",
            "match",
            "rotation",
            "random",
            "shrink",
            "ordinary",
            "cond20",
            "shrink+cond20",
            "direction",
            "conditional",
            "selected",
        ]
    )
    locks = {c: json.loads((P / f"{c}.json").read_text()) for c in centers}
    (D / "locks.json").write_text(json.dumps(locks, indent=2))
    robust = []
    for c in centers:
        z = locks[c]
        Y = y[groups == c]
        if z["III"]:
            robust.extend(
                pd.read_csv(P / f"{c}_interaction.csv")
                .assign(status="source")
                .to_dict("records")
            )
        else:
            robust.append(
                dict(outer=c, status="stopped", direction=z["I"], conditional=z["II"])
            )
        with np.load(P / f"{c}_outer_reference.npz") as ref:
            b = ref["b"]
            delta = ref["delta"][groups == c].astype(float)
            base = b[groups == c].astype(float)
            tr = np.flatnonzero(groups != c)
            tau = np.median(abs(b[tr[y[tr] == 1], None] - b[tr[y[tr] == 0]]))
            for k, M in matrix(T.tensor(ref["S"])).items():
                e = np.linalg.eigvalsh(M.double().numpy())
                p = e.clip(1e-14) / e.sum()
                covs.append(
                    dict(
                        center=c,
                        kind=k,
                        trace=e.sum(),
                        min_eig=e.min(),
                        max_eig=e.max(),
                        effective_rank=np.exp(-p @ np.log(p)),
                        condition=e.max() / max(1e-14, e.min()),
                    )
                )

        def freq(n):
            return rng.multinomial(int(n), np.ones(int(n)) / n, 2000) / n

        A, B = freq(Y.sum()), freq((1 - Y).sum())
        for m in common:
            ps = []
            real = {
                "direction": z["direction"],
                "conditional": z["pair"],
                "selected": z["selected"],
                "scale": "ABMIL",
                "temp": "ABMIL",
                "match": "ABMIL",
                "prior": "ABMIL",
            }.get(m, m)
            for seed in SEEDS:
                f = get(c, "outer", real, seed)
                r = f["z"].astype(float)
                np.testing.assert_allclose(f["prior"], base, atol=1e-5)
                if m == "prior":
                    r *= 0
                if m in ["scale", "match"]:
                    r *= z["scale"][m]
                score = base + r
                if m == "temp":
                    score = score / z["scale"]["temp"]
                prob = expit(score)
                ps.append(prob)
                ok = (score >= 0) == Y
                prior_ok = (base >= 0) == Y
                good = Y == 1
                dist = abs(base[good, None] - base[None, ~good])
                gap = score[good, None] - score[None, ~good]
                pair = (gap > 0) + 0.5 * (gap == 0)
                hard = abs(base) <= 1
                u = metrics(c, "outer", real, seed)
                row = dict(
                    center=c,
                    method=m,
                    implementation=real,
                    seed=seed,
                    **stats(Y, prob),
                    nll=log_loss(Y, prob),
                    base_nll_gain=log_loss(Y, expit(base)) - log_loss(Y, prob),
                    oct_auc=roc_auc_score(Y, r),
                    near_accuracy=pair[dist <= tau].mean(),
                    far_accuracy=pair[dist > tau].mean(),
                    hard_accuracy=ok[hard].mean(),
                    easy_accuracy=ok[~hard].mean(),
                    corrected=(ok & ~prior_ok).sum(),
                    introduced=(~ok & prior_ok).sum(),
                    logit_sd=r.std(),
                    **{
                        k: u[k]
                        for k in [
                            "entropy",
                            "effective_frames",
                            "impact_var",
                            "params",
                            "ms",
                            "reg",
                            "seconds",
                        ]
                    },
                )
                if m == "prior":
                    for key in [
                        "entropy",
                        "effective_frames",
                        "impact_var",
                        "params",
                        "ms",
                        "reg",
                        "seconds",
                    ]:
                        row[key] = np.nan
                if m in ["match", "scale"]:
                    row["impact_var"] *= z["scale"][m] ** 2
                if m == "temp":
                    row["impact_var"] /= z["scale"]["temp"] ** 2
                    row["logit_sd"] /= z["scale"]["temp"]
                if "replay_mae" in f:
                    row["cache_replay_mae"] = float(f["replay_mae"])
                rows.append(row)
                tag = dict(center=c, method=m, seed=seed)
                if m in [
                    "fv50",
                    "ABMIL",
                    "fullvar",
                    "weighted",
                    "direction",
                    "conditional",
                    "rotation",
                    "shrink",
                    "cond20",
                    "shrink+cond20",
                    "ordinary",
                    "selected",
                ]:
                    a = f["a"].reshape(len(Y), 120).astype(float)
                    v = f["v"].reshape(len(Y), 120).astype(float)
                    w = softmax(a, 1)
                    z0 = (w * v).sum(1)
                    for item in intervention(a, v, base, Y):
                        flip.append(tag | item)
                    d = delta.reshape(-1, 12, 10)
                    d = (d - d.mean(2, keepdims=True)).reshape(-1, 120)
                    lin = (w * (v - z0[:, None]) * d).sum(1)
                    for scale in [0.1, 0.5, 1]:
                        true = (softmax(a + scale * d, 1) * v).sum(1) - z0
                        pert.append(
                            tag
                            | dict(
                                amplitude=scale,
                                actual_rms=np.sqrt((true**2).mean()),
                                approx_error=np.sqrt(
                                    ((true - scale * lin) ** 2).mean()
                                ),
                                flip=(
                                    (z0 + base >= 0) != (z0 + base + true >= 0)
                                ).mean(),
                            )
                        )
                if m != "prior":
                    for item in permutations(base, r, Y):
                        perm.append(tag | item)
            p = np.stack(ps)
            a = p[:, Y == 1, None] - p[:, None, Y == 0]
            boot[c, m] = ((A @ ((a > 0) + 0.5 * (a == 0)).mean(0)) * B).sum(1)
        if z["III"]:
            from structured_objectives import RANK

            for m in RANK + [z["direction"] + "+" + z["pair"]]:
                for seed in SEEDS:
                    robust.append(
                        metrics(c, "outer", m, seed) | dict(status="external")
                    )
    d = pd.DataFrame(rows)
    d.to_csv(D / "detail.csv", index=False)
    cc = d.drop(columns=["implementation", "seed"]).groupby(["method", "center"]).mean()
    cc["gain"] = (
        cc.auc - cc.loc["prior"].auc.reindex(cc.index.get_level_values(1)).values
    )
    cc.to_csv(D / "per_center.csv")
    s = cc.groupby(level=0).mean()
    s["worst_auc"] = cc.auc.groupby(level=0).min()
    s[["corrected", "introduced"]] = cc.groupby(level=0)[
        ["corrected", "introduced"]
    ].sum()
    p = pd.DataFrame(perm)
    p.to_csv(D / "permutation.csv", index=False)
    s["matched_permutation_gap"] = (
        p[p.test == "matched"].groupby("method").correct_minus_permuted.mean()
    )
    sam = pd.DataFrame(flip)
    sam.to_csv(D / "sampling_intervention.csv", index=False)
    s["sampling_flip"] = sam.groupby("method").flip.mean()
    s.to_csv(D / "summary.csv")
    pd.DataFrame(pert).to_csv(D / "finite_proxy.csv", index=False)
    pd.DataFrame(covs).to_csv(D / "covariance_spectrum.csv", index=False)
    pd.DataFrame(robust).to_csv(D / "robust_ranking.csv", index=False)
    hist = pd.read_csv("results/predictive/summary.csv").set_index("method")
    orig = s.loc[["old_" + m for m in CORE]].copy()
    orig.index = CORE
    h = hist.loc[["prior", "oct", "pale"]].copy()
    h["source"] = "historical_replay"
    orig["source"] = "in_sample_refit"
    base = pd.concat([h, orig])
    base["previous_auc"] = hist.auc.reindex(base.index)
    base["difference"] = base.auc - base.previous_auc
    base.to_csv(D / "baseline_reproduction.csv", index_label="method")

    def paired(weights):
        v = np.array(
            [sum(w * boot[c, m] for m, w in weights.items()) for c in centers]
        ).mean(0)
        delta = sum(w * s.loc[m, "auc"] for m, w in weights.items())
        lo, hi = np.percentile(v, [2.5, 97.5])
        return dict(
            delta=delta,
            lo=lo,
            hi=hi,
            p=min(1, 2 * (1 + min((v <= 0).sum(), (v >= 0).sum())) / 2001),
        )

    for c in centers:
        a = cc.xs(c, level=1).auc
        factor.append(
            dict(
                center=c,
                neither=a.ABMIL,
                directional=a.shrink,
                conditional=a.cond20,
                both=a["shrink+cond20"],
                interaction=a["shrink+cond20"] - a.shrink - a.cond20 + a.ABMIL,
            )
        )
    pd.DataFrame(factor).to_csv(D / "factorial_ablation.csv", index=False)
    tests = [
        (m, r)
        for m in ["direction", "conditional", "shrink+cond20", "selected"]
        for r in ["fv50", "weighted"]
    ]
    tests += [
        ("direction", "rotation"),
        ("direction", "random"),
        ("conditional", "ordinary"),
        ("conditional", "ABMIL"),
        ("shrink+cond20", "shrink"),
        ("shrink+cond20", "cond20"),
    ]
    out = [dict(method=m, ref=r, **paired({m: 1, r: -1})) for m, r in tests]
    out.append(
        dict(
            method="interaction",
            ref="zero",
            **paired({"shrink+cond20": 1, "ABMIL": 1, "shrink": -1, "cond20": -1}),
        )
    )
    for m, r in [
        ("fv50", m)
        for m in [
            "prior",
            "ABMIL",
            "scale",
            "temp",
            "match",
            "regroup",
            "jac",
            "L2",
            "old_fv50",
        ]
    ] + [
        ("fullvar", "old_fullvar"),
        ("weighted", "old_weighted"),
        ("ABMIL", "old_ABMIL"),
    ]:
        out.append(dict(method=m, ref=r, **paired({m: 1, r: -1})))
    t = pd.DataFrame(out)
    idx = t.p.sort_values().index
    t.loc[idx, "holm"] = np.minimum(
        1, np.maximum.accumulate(t.p.loc[idx].values * np.arange(len(t), 0, -1))
    )
    t.to_csv(D / "paired_bootstrap.csv", index=False)
    print("PASS", len(d), len(t), len(sam))


if __name__ == "__main__":
    report()
