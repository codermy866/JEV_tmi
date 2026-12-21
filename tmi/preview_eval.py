from study import np, pd, centers, groups, y, Path, expit, unique
from metrics import bootstrap, auc, losses
import sys

folder = Path("preview")
weights = bootstrap().astype(float)


def evaluate(phase):
    all_results = []
    for seed in (17, 29, 43):
        pieces = []
        for c in centers:
            d = np.load(folder / f"private_{phase}_{seed}_{c}.npz")
            ix = d["patient"]
            truth = d["truth"].astype(float)
            hidden = d["hidden"]
            pilot = np.setdiff1d(np.arange(10), hidden)
            observed = truth[:, pilot]
            target = truth[:, hidden]
            base = target[:, :, 0].var(1, ddof=1)
            linear = (
                np.linspace(0, 1, 10)[hidden, None]
                if phase != "prefix"
                else np.zeros((8, 1))
            )
            predictions = {
                key: d[key].astype(float)
                for key in d.files
                if key + "_latent_mse" in d.files
            }
            predictions["constant"] = np.repeat(
                observed.mean(1, keepdims=True), 8, axis=1
            )
            if phase != "prefix":
                predictions["linear"] = (
                    observed[:, :1] * (1 - linear) + observed[:, 1:] * linear
                )
            for name, estimate in predictions.items():
                residual = target - estimate
                var = residual[:, :, 0].var(1, ddof=1)
                unit = pd.DataFrame(
                    dict(
                        patient=ix,
                        base=base,
                        var=var,
                        bias=residual[:, :, 0].mean(1),
                        impute_mse=residual[:, :, 0].mean(1) ** 2,
                        corrected_mse=(1 / 1 - 1 / 8) * var,
                        latent_mse=d.get(name + "_latent_mse", np.nan),
                    )
                )
                unit = unit.groupby("patient").mean()
                unit["method"] = name
                unit["seed"] = seed
                pieces.append(unit.reset_index())
        all_results.extend(pieces)
    frame = pd.concat(all_results)
    summary = []
    raw = {}
    for name, part in frame.groupby("method"):
        values = part.groupby("patient").mean(numeric_only=True).sort_index()
        np.testing.assert_array_equal(values.index, np.arange(len(y)))
        raw[name] = values
        for c, idx in [
            ("all", np.ones(len(y), bool)),
            ("unique", unique),
            *[(c, groups == c) for c in centers],
        ]:
            avg = values.loc[idx].mean()
            summary.append(
                dict(
                    phase=phase,
                    method=name,
                    center=c,
                    n=idx.sum(),
                    reduction=1 - avg["var"] / avg.base,
                    latent_mse=avg.latent_mse,
                    impute_mse=avg.impute_mse,
                    corrected_mse=avg.corrected_mse,
                    prediction_bias=-avg.bias,
                )
            )
    comparisons = []
    for name, a in raw.items():
        for ref in ["constant", "order", "pixel_latent", "size", "pixel"]:
            if ref not in raw or ref == name:
                continue
            b = raw[ref]
            delta = (b["var"] - a["var"]).values
            base = a.base.values
            draws = (weights @ delta) / (weights @ base)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            comparisons.append(
                dict(
                    method=name,
                    ref=ref,
                    extra_reduction=delta.sum() / base.sum(),
                    lo=lo,
                    hi=hi,
                )
            )
    pd.DataFrame(summary).to_csv(folder / f"{phase}_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(folder / f"{phase}_paired.csv", index=False)
    print(pd.DataFrame(summary).query('center=="all"').round(6).to_string(index=False))


def patient():
    records = []
    for seed in [17, 29, 43]:
        for c in centers:
            d = np.load(folder / f"private_meta_{seed}_{c}.npz")
            ix = d["patient"][::12]
            te = y[ix]
            truth = d["truth"].astype(float)
            target = truth[:, 1:9]
            observed = truth[:, [0, 9]]
            full = truth.sum(1).reshape(-1, 12, 2).sum(1)
            pfull = expit(d["t"] + full[:, 0] / full[:, 1])
            rng = np.random.default_rng(99)
            orders = rng.random((20, len(target), 8)).argsort(2)
            for name in ["constant", "order", "adjacent", "opposite", "size"]:
                predicted = (
                    d[name].astype(float)
                    if name != "constant"
                    else np.repeat(observed.mean(1, keepdims=True), 8, 1)
                )
                for m in [0, 1, 2, 4, 8]:
                    est = (observed.sum(1) + predicted.sum(1))[None]
                    if m:
                        residual = target - predicted
                        est = est + 8 * residual[
                            np.arange(len(target))[None, :, None], orders[:, :, :m]
                        ].mean(2)
                    totals = est.reshape(len(est), len(ix), 12, 2).sum(2)
                    assert (totals[:, :, 1] > 0).all()
                    p = expit(d["t"] + totals[:, :, 0] / totals[:, :, 1])
                    if m == 8:
                        np.testing.assert_allclose(p[0], pfull)
                    records.append(
                        dict(
                            seed=seed,
                            center=c,
                            n=len(ix),
                            method=name,
                            frames=24 + 12 * m,
                            auc=np.mean([auc(te, row) for row in p]),
                            nll=losses(te, p).mean(),
                            agreement=np.mean(
                                (totals[:, :, 0] >= 0) == (full[:, 0] >= 0)
                            ),
                            mae=np.abs(p - pfull).mean(),
                            brier=((p - te) ** 2).mean(),
                        )
                    )
    df = pd.DataFrame(records)
    df.to_csv(folder / "patient_folds.csv", index=False)
    output = []
    for (method, k), a in df.groupby(["method", "frames"]):
        output.append(
            dict(
                method=method,
                frames=k,
                macro_auc=a.auc.mean(),
                **{
                    m: np.average(a[m], weights=a.n)
                    for m in ["mae", "agreement", "nll", "brier"]
                },
            )
        )
    pd.DataFrame(output).to_csv(folder / "patient.csv", index=False)


if __name__ == "__main__":
    for phase in sys.argv[1:]:
        evaluate(phase)
        if phase == "meta":
            patient()
