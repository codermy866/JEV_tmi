"""Additional paired output attenuation diagnostic on identical ABMIL logits."""

from structured_screen import get, centers, SEEDS, P, D, y, np, pd, json
from structured_interventions import intervention


def run():
    rows = []
    for c in centers:
        factors = json.loads((P / f"{c}.json").read_text())["scale"]
        for seed in SEEDS:
            for m in ["scale", "match", "temp", "L2", "jac", "regroup", "random"]:
                f = get(c, "outer", "ABMIL" if m in factors else m, seed)
                Y = y[f["ids"]]
                b = f["prior"].astype(float)
                a, v = [f[k].reshape(len(Y), 120).astype(float) for k in ["a", "v"]]
                if m == "temp":
                    b /= factors[m]
                    v /= factors[m]
                elif m in factors:
                    v *= factors[m]
                for row in intervention(a, v, b, Y):
                    rows.append(dict(center=c, seed=seed, method=m, **row))
    prior = pd.read_csv(D / "sampling_intervention.csv")
    data = pd.concat(
        [prior[~prior.method.isin(set(r["method"] for r in rows))], pd.DataFrame(rows)],
        ignore_index=True,
    )
    assert not data.duplicated(["center", "seed", "method", "test"]).any()
    data.to_csv(D / "sampling_intervention.csv", index=False)
    s = pd.read_csv(D / "summary.csv").set_index("method")
    s["sampling_flip"] = data.groupby("method").flip.mean()
    s.to_csv(D / "summary.csv")
    print(s.sampling_flip)


if __name__ == "__main__":
    run()
