"""Independent image-coordinate check, label-blind random subjects within center."""

from concurrent.futures import ProcessPoolExecutor

from scipy.ndimage import uniform_filter

from phys_audit import D, corr, pd
from phys_read import Image, centers, groups, np, path, rows


def measure(pair):
    i, s = pair
    seq = rows[i]["oct_sites"][str(s)]
    full = []
    for name in seq:
        with Image.open(path(name)) as im:
            full.append(
                np.array(
                    im.convert("L").resize((28, 28), Image.Resampling.BOX), dtype=float
                )
            )
    with np.load(f"private/surface/{i}.npz") as z:
        data = {
            "full": np.stack(full),
            "crop": z["raw"].reshape(12, 10, 28, 28)[s - 1],
            "aligned": z["aligned"].reshape(12, 10, 28, 28)[s - 1],
        }
    result = []
    for coord, x in data.items():
        for lag in (1, 5, 9):

            def score(t):
                return corr(
                    t[:-lag].reshape(10 - lag, -1), t[lag:].reshape(10 - lag, -1)
                ).mean()

            result.append(
                dict(
                    center=groups[i],
                    coordinate=coord,
                    lag=lag,
                    correlation=score(x),
                    highpass=score(x - uniform_filter(x, (1, 3, 3))),
                )
            )
    return result


if __name__ == "__main__":
    rng = np.random.default_rng(2112)
    pairs = [
        (i, int(rng.integers(1, 13)))
        for c in centers
        for i in rng.choice(np.flatnonzero(groups == c), 32, replace=False)
    ]
    with ProcessPoolExecutor(5) as pool:
        df = pd.DataFrame([v for sub in pool.map(measure, pairs) for v in sub])
    df.groupby(["center", "coordinate", "lag"]).mean().to_csv(
        D / "coordinate_check.csv"
    )
