from predictive_jev import Predictor, torch, sizes, sites, out, N, groups, centers, np
import pandas as pd
from sklearn.linear_model import Ridge
from time import perf_counter


def demean(x):
    return x - x.mean(1, keepdims=True)


def controls(phase):
    hidden = np.arange(1, 9) if phase == "pixel" else np.arange(2, 10)
    pixels = np.load(out / "private_pixels.npz")["pixels"].astype(float) / 255
    x = pixels.reshape(N, 10, 6, 4, 12, 4).mean((3, 5)).reshape(N, 10, 72)
    meta = np.log(sizes[np.arange(N), sites])
    features = {"mean": x.mean(2, keepdims=True), "size": meta[:, :, None], "grid": x}
    result = []
    for c in centers:
        d = np.load(out / f"private_{c}.npz")
        all_e = (d["w"] * (d["v"] - d["t"])).reshape(N, 12, 10)
        e = all_e[np.arange(N), sites]
        target = demean(e[:, hidden])
        tr = groups != c
        for key, aux in features.items():
            z = demean(aux[:, hidden])
            dim = z.shape[-1]
            model = Ridge(alpha=1.0).fit(z[tr].reshape(-1, dim), target[tr].ravel())
            pred = model.predict(z[~tr].reshape(-1, dim)).reshape(-1, 8)
            for shift in [0, 4]:
                residual = target[~tr] - np.roll(pred, shift, 1)
                result.append(
                    dict(
                        phase=phase,
                        center=c,
                        feature=key,
                        shift=shift,
                        base_ss=(target[~tr] ** 2).sum(),
                        error_ss=(residual**2).sum(),
                    )
                )
    return result


if __name__ == "__main__":
    table = pd.DataFrame(controls("pixel") + controls("prefix"))
    table.to_csv(out / "controls.csv", index=False)
    summary = table.groupby(["phase", "feature", "shift"]).sum(numeric_only=True)
    print(1 - summary.error_ss / summary.base_ss)
    net = Predictor(55, True).eval()
    timing = []
    with torch.no_grad():
        for n in (1, 12):
            ctx = torch.randn(n, 10, 55)
            image = torch.randn(n, 10, 1, 24, 48)
            for _ in range(10):
                net(ctx, image)
            start = perf_counter()
            for _ in range(500):
                net(ctx, image)
            timing.append(
                dict(
                    sites=n,
                    ms_per_batch=(perf_counter() - start) * 2,
                    parameters=sum(a.numel() for a in net.parameters()),
                )
            )
    pd.DataFrame(timing).to_csv(out / "cpu.csv", index=False)
