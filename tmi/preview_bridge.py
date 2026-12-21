"""Fit a source-only interpolation rule using relative distances to pilot previews."""

from study import np, pd, groups, centers, y, Path
from metrics import bootstrap
from preview_pixels import sites
from sklearn.linear_model import Ridge

out = Path("preview")
images = np.load(out / "private_pixels.npz")["pixels"].astype(float) / 255
features = [
    images,
    np.diff(images, axis=2),
    np.diff(images, axis=3),
    images.reshape(len(y), 10, 6, 4, 12, 4).mean((3, 5)),
]
weights = bootstrap()


def center(x):
    return x - x.mean(1, keepdims=True)


def run(pilot):
    hidden = np.setdiff1d(np.arange(10), pilot)
    phase = "pixel" if pilot == [0, 9] else "prefix"
    distances = []
    for img in features:
        flat = img.reshape(len(y), 10, -1)
        for j in pilot:
            dist = np.sqrt(((flat[:, hidden] - flat[:, j : j + 1]) ** 2).mean(2))
            distances.append(dist / dist.mean(1, keepdims=True).clip(1e-5))
    dist = center(np.stack(distances, 2))
    base = np.zeros(len(y))
    errors = {key: np.zeros(len(y)) for key in ["order", "distance", "shifted"]}
    for c in centers:
        source = groups != c
        d = np.load(out / f"private_{c}.npz")
        signed = (d["w"] * (d["v"] - d["t"])).reshape(len(y), 12, 10)[
            np.arange(len(y)), sites
        ]
        target = center(signed[:, hidden])
        base[~source] = (target[~source] ** 2).mean(1)
        delta = (signed[:, pilot[1]] - signed[:, pilot[0]])[:, None, None]
        x = np.broadcast_to(center(np.eye(8)[None]), (len(y), 8, 8)) * delta
        for name in errors:
            design = x
            if name != "order":
                aux = np.roll(dist, 4, axis=1) if name == "shifted" else dist
                design = np.concatenate([x, delta * aux], 2)
            model = Ridge(alpha=10, fit_intercept=False).fit(
                design[source].reshape(-1, design.shape[-1]), target[source].ravel()
            )
            residual = target[~source] - design[~source] @ model.coef_
            errors[name][~source] = (residual**2).mean(1)
    results = []
    for key, value in errors.items():
        delta = errors["order"] - value
        lo, hi = np.quantile((weights @ delta) / (weights @ base), [0.025, 0.975])
        results.append(
            dict(
                phase=phase,
                method=key,
                reduction=1 - value.sum() / base.sum(),
                improvement=delta.sum() / base.sum(),
                low=lo,
                high=hi,
            )
        )
    return results


if __name__ == "__main__":
    df = pd.DataFrame(run([0, 9]) + run([0, 1]))
    df.to_csv(out / "bridge.csv", index=False)
    print(df)
