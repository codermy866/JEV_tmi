import time

from PIL import Image
from scipy.ndimage import gaussian_filter1d, median_filter

from study import Path, centers, groups, np, y

dest = Path("private/surface")
dest.mkdir(exist_ok=True)


def surface(x):
    # first sustained leading edge per 14 pixel strip, cautious secondary edge flag
    strip = x.reshape(-1, 224, 16, 14).mean(3, dtype=np.float32)
    smooth = gaussian_filter1d(strip, 1.2, axis=1)
    edge = smooth[:, 4:] - smooth[:, :-4]
    hit = (edge[:, :125] > 22) & (smooth[:, 4:129] > 48)
    first = hit.argmax(1) + 2
    mid = median_filter(first, size=(1, 5))
    strength = np.take_along_axis(edge, (first - 2)[:, None], 1)[:, 0]
    ok = hit.any(1) & (abs(mid - first) <= 6) & (mid > 5)
    conf = (ok * np.clip(strength / 35, 0, 1)).mean(1)
    fail = conf < 0.55
    sf = median_filter(np.where(ok, first, mid), size=(1, 5))
    candidate = (np.arange(edge.shape[1])[None, :, None] > sf[:, None] + 10) & (
        np.arange(edge.shape[1])[None, :, None] < sf[:, None] + 75
    )
    alt = np.where(candidate, edge, -1e3).max(1)
    ambiguity = (alt > 22).mean(1)
    # median replacement for unreliable strips only, never replace the input in failed frames
    sf = np.where(ok, sf, np.median(sf, 1)[:, None])
    return sf, conf, fail, ambiguity


def align(x, sf, fail):
    shift = np.where(fail[:, None], 0, sf - 48).astype(int)
    ix = np.arange(224)[None, :, None] + shift[:, None, :]
    return np.take_along_axis(
        x.reshape(-1, 224, 16, 14), ix.clip(0, 223)[..., None], axis=1
    ).reshape(-1, 224, 224)


def analyze(p):
    a = np.load(p)
    x = a["x"][:, :, :, 0]
    sf, confidence, fail, amb = surface(x)
    al = align(x, sf, fail)

    def mean(z):
        return z.mean((1, 2))

    def down(z):
        return z.reshape(120, 28, 8, 28, 8).mean((2, 4))

    quality = np.stack(
        [
            mean(x),
            x.std((1, 2)),
            mean(abs(np.diff(x.astype(float), axis=1))),
            mean(x >= 250),
            mean(al[:, 50:96]),
            mean(al[:, 96:142]),
            mean(al[:, 142:188]),
            sf.mean(1),
            sf.std(1),
            confidence,
            fail,
            amb,
        ],
        1,
    )
    tmp = dest / "temp.npz"
    np.savez(
        tmp,
        s=sf,
        conf=confidence,
        failed=fail,
        amb=amb,
        metrics=quality,
        raw=down(x),
        aligned=down(al),
        dims=a["dims"],
        tags=a["tags"],
    )
    tmp.replace(dest / p.name)


def panels():
    pics = []
    for c in centers:
        for label in (0, 1):
            ids = [
                int(p.stem)
                for p in dest.glob("[0-9]*.npz")
                if groups[int(p.stem)] == c and y[int(p.stem)] == label
            ]
            if not ids:
                return
            i = min(ids)
            a = np.load(dest / f"{i}.npz")
            x = np.load(f"private/pixels/{i}.npz")["x"][[0, 1, 9, a["conf"].argmin()]]
            s = a["s"][[0, 1, 9, a["conf"].argmin()]]
            for j in range(4):
                x[j, s[j].repeat(14).astype(int), np.arange(224)] = [255, 65, 20]
            pics.append(np.hstack(x))
    Image.fromarray(np.vstack(pics)).save("private/surface_check.png")


if __name__ == "__main__":
    while True:
        files = [
            p
            for p in Path("private/pixels").glob("[0-9]*.npz")
            if p.stem.isdigit() and not (dest / p.name).exists()
        ]
        for p in files:
            analyze(p)
        if not Path("private/surface_check.png").exists():
            panels()
        if len(list(dest.glob("[0-9]*.npz"))) == 984:
            panels()
            break
        time.sleep(5)
