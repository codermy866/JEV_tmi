import sys, time, json
from structured_base import (
    P,
    D,
    T,
    np,
    pd,
    loc,
    loadX,
    split,
    fit,
    device,
    SEEDS,
    y,
    groups,
    centers,
    expit,
    roc_auc_score,
)
from structured_features import Controls, FEAT, MECH
from structured_objectives import Objective, DIRECTIONS, COND, RANK
from sklearn.metrics import average_precision_score, log_loss

CORE = ["ABMIL", "fullvar", "fv50", "weighted"]
FEATURE = FEAT + ["oct_" + m for m in FEAT]
I = ["diagonal", "empirical", "shrink"]
II = ["cond05", "cond20", "cond50"]


def inner(c):
    return [h for h in centers if h != c]


def get(c, h, m, s):
    with np.load(loc(c, h, m, s)) as f:
        assert np.array_equal(
            f["ids"], np.flatnonzero(groups == (c if h == "outer" else h))
        )
        return dict(f)


def metrics(c, h, m, s):
    f = get(c, h, m, s)
    Y = y[f["ids"]]
    r = f["z"].astype(float)
    base = f["prior"].astype(float)
    z = r if m.startswith("oct_") else base + r
    p = expit(z)
    w = f["a"].reshape(len(r), 120).astype(float)
    w = np.exp(w - w.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    q = 120 * w * (f["v"].reshape(w.shape) - r[:, None])
    ent = -(w * np.log(w.clip(1e-30))).sum(1)
    row = dict(
        outer=c,
        held=h,
        method=m,
        seed=s,
        auc=roc_auc_score(Y, p),
        oct_auc=roc_auc_score(Y, r),
        ap=average_precision_score(Y, p),
        brier=((p - Y) ** 2).mean(),
        nll=log_loss(Y, p),
        entropy=ent.mean(),
        effective_frames=np.exp(ent).mean(),
        impact_var=q.reshape(-1, 10).var(1).mean(),
        logit_sd=r.std(),
        reg=float(f["loss"][1]),
        params=int(f["params"]),
        seconds=float(f["seconds"]),
        ms=float(f["ms"]),
    )
    if "pair" in f:
        if m == "newton":
            row.update(clipped=f["pair"][0], max_target=f["maxima"][1])
        else:
            row.update(
                pair_ess=f["pair"][0],
                risk_gap=f["pair"][1],
                max_pairs=f["maxima"][2:].max(),
            )
    return row


def table(c, names, seeds):
    return pd.DataFrame(
        [metrics(c, h, m, s) for m in names for h in inner(c) for s in seeds]
    )


def order(df, methods):
    a = df.groupby("method").auc.mean()
    return sorted(methods, key=lambda m: -a[m])


def stable(df, m, refs):
    a = df.groupby(["method", "held"]).auc.mean().unstack()
    return bool(
        all(
            (a.loc[m] - a.loc[r]).mean() > 0.001 and (a.loc[m] > a.loc[r]).sum() >= 3
            for r in refs
        )
    )


def train_set(X, c, methods, seeds, outer=False):
    for h in ["outer"] if outer else inner(c):
        if all(loc(c, h, m, s).exists() for m in methods for s in seeds):
            continue
        data = split(X, c, h)
        ctrl = Controls(data)
        obj = Objective(data, c, h)
        for m in methods:
            for s in seeds:
                fit(data, c, h, m, s, ctrl if m in FEATURE + MECH else obj)
        del obj, ctrl, data


def run(c, X):
    train_set(X, c, DIRECTIONS + COND, [17])
    first = table(c, CORE + MECH + FEATURE + DIRECTIONS + COND, [17])
    first.to_csv(P / f"{c}_screen.csv", index=False)
    a = order(first, I)[:2]
    b = order(first, II)[:2]
    refsI = ["fv50", "rotation", "random"]
    refsII = ["ABMIL", "ordinary"]
    confirm = list(
        dict.fromkeys(a + b + ["rotation", "random", "ordinary", "shrink", "cond20"])
    )
    train_set(X, c, confirm, [29, 43])
    sec = table(c, CORE + confirm, SEEDS)
    sec.to_csv(P / f"{c}_confirm.csv", index=False)

    def choose(names, refs):
        valid = [m for m in names if stable(first, m, refs) and stable(sec, m, refs)]
        return order(sec, valid or names)[0], bool(valid)

    m, ok1 = choose(a, refsI)
    n, ok2 = choose(b, refsII)
    gate = ok1 and ok2
    print("LOCK", c, m, ok1, n, ok2, flush=True)
    # Fixed 2x2 mechanism diagnostic; expanding the robust optimization requires both signals.
    train_set(X, c, ["shrink+cond20"], SEEDS)
    if gate:
        train_set(X, c, RANK + [m + "+" + n], SEEDS)
        table(c, RANK + [m + "+" + n], SEEDS).to_csv(
            P / f"{c}_interaction.csv", index=False
        )
    scale = {}
    for tag in ["scale", "temp", "match"]:
        opts = (
            np.array([0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
            if tag != "temp"
            else np.array([0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4])
        )
        losses = []
        for h in inner(c):
            for seed in SEEDS:
                f = get(c, h, "ABMIL", seed)
                r = f["z"]
                b0 = f["prior"]
                Y = y[f["ids"]]
                if tag == "match":
                    losses.append(
                        abs(opts * r.std() - get(c, h, "fv50", seed)["z"].std())
                    )
                else:
                    losses.append(
                        [
                            log_loss(
                                Y,
                                expit(
                                    (
                                        (r + b0) / v if tag == "temp" else b0 + v * r
                                    ).astype(float)
                                ),
                            )
                            for v in opts
                        ]
                    )
        scale[tag] = float(opts[np.mean(losses, 0).argmin()])
    # Predeclared comparator and fallback; external labels are never used to select.
    chosen = m if ok1 else n if ok2 else "fv50"
    if gate:
        ss = table(c, [m, n, m + "+" + n] + RANK, SEEDS)
        chosen = order(ss, [m, n, m + "+" + n] + RANK)[0]
    if chosen != "fv50" and not stable(
        table(c, list(set([chosen, "fv50", "weighted"])), SEEDS),
        chosen,
        ["fv50", "weighted"],
    ):
        chosen = "fv50"
    z = dict(
        direction=m,
        pair=n,
        I=ok1,
        II=ok2,
        III=gate,
        selected=chosen,
        scale=scale,
        top_I=a,
        top_II=b,
        feature_gain=max(
            first[first.method.str.startswith("oct_")].groupby("method").auc.mean()
        )
        - first[first.method == "oct_linear"].auc.mean(),
    )
    (P / f"{c}.json").write_text(json.dumps(z))


def main(phase, worker):
    device()
    X = loadX()
    if phase == "screen":
        for c in centers[worker::2]:
            run(c, X)
    else:
        for c in centers:
            assert (P / f"{c}.json").exists()
        for c in centers[worker::2]:
            z = json.loads((P / f"{c}.json").read_text())
            methods = list(
                dict.fromkeys(
                    MECH
                    + [
                        "rotation",
                        "random",
                        "shrink",
                        "ordinary",
                        "cond20",
                        "shrink+cond20",
                    ]
                    + z["top_I"]
                    + z["top_II"]
                    + (RANK + [z["direction"] + "+" + z["pair"]] if z["III"] else [])
                )
            )
            train_set(X, c, methods, SEEDS, True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
