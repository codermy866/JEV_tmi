import os
from study import rows, np, pd, Path, json
from benchmark import root
import hashlib, time, io
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

folder = Path("preview")
sites = np.random.default_rng(431).integers(0, 12, len(rows))


def paths(i, s):
    return [
        Path(p.replace(os.getenv("JEV_OLD_PREFIX", "/"), os.getenv("JEV_NEW_PREFIX", "/"), 1))
        for p in rows[i]["oct_sites"][str(s + 1)]
    ]


def decode(i):
    out = []
    times = []
    for p in paths(i, sites[i]):
        start = time.perf_counter()
        blob = p.read_bytes()
        mid = time.perf_counter()
        assert hashlib.sha256(blob).hexdigest() == hashes[str(p)]
        img = Image.open(io.BytesIO(blob)).convert("L")
        w, h = img.size
        crop = img.crop((w // 6, h // 8, 5 * w // 6, 7 * h // 8))
        out.append(np.asarray(crop.resize((48, 24), Image.Resampling.BOX)))
        times.append([len(blob), mid - start, time.perf_counter() - mid])
    return i, out, times


if __name__ == "__main__":
    hashes = json.loads(
        (root / "197_rime_jev_20261012/private/FRAME_IMAGE_HASHES.json").read_text()
    )
    pixels = np.zeros((len(rows), 10, 24, 48), np.uint8)
    cost = np.zeros((len(rows), 10, 3))
    start = time.perf_counter()
    with ProcessPoolExecutor(8) as pool:
        for j, (i, p, t) in enumerate(
            pool.map(
                decode, sorted(range(len(rows)), key=lambda i: paths(i, sites[i])[0])
            )
        ):
            pixels[i] = p
            cost[i] = t
            if j % 100 == 0:
                print(j, time.perf_counter() - start, flush=True)
    elapsed = time.perf_counter() - start
    np.savez_compressed(
        folder / "private_pixels.npz", pixels=pixels, sites=sites, cost=cost
    )
    pd.DataFrame(
        [
            dict(
                frames=cost.size // 3,
                GB=cost[:, :, 0].sum() / 1e9,
                wall=elapsed,
                read_ms=cost[:, :, 1].mean() * 1e3,
                decode_hash_ms=cost[:, :, 2].mean() * 1e3,
            )
        ]
    ).to_csv(folder / "cost.csv", index=False)
