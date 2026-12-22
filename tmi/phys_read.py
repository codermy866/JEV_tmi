import hashlib
import io
import os
import time
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

from study import Path, centers, groups, json, np, rows, stage, y

root = Path("private/pixels")
root.mkdir(exist_ok=True)
hashes = json.loads(
    (
        stage(196).parent / "197_rime_jev_20261012/private/FRAME_IMAGE_HASHES.json"
    ).read_text()
)


def path(s):
    return Path(
        s.replace(os.environ["JEV_OLD_PREFIX"], os.environ["JEV_NEW_PREFIX"], 1)
    )


def read(i):
    dst = root / f"{i}.npz"
    if dst.exists():
        return
    imgs = []
    dims = []
    tags = []
    for s in range(1, 13):
        for raw in rows[i]["oct_sites"][str(s)]:
            p = path(raw)
            blob = p.read_bytes()
            assert hashes[str(p)] == hashlib.sha256(blob).hexdigest()
            src = Image.open(io.BytesIO(blob))
            tags.append(",".join(sorted(src.info.keys())))
            w, h = src.size
            dims.append((w, h, len(blob)))
            im = src.convert("RGB").resize(
                (int(256 * w / h), 256) if w >= h else (256, int(256 * h / w)),
                Image.Resampling.BILINEAR,
            )
            x = round((im.width - 224) / 2)
            z = round((im.height - 224) / 2)
            imgs.append(np.asarray(im.crop((x, z, x + 224, z + 224))))
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, x=imgs, dims=dims, tags=tags)
    tmp.replace(dst)


if __name__ == "__main__":
    order = sorted(range(len(rows)), key=lambda i: path(rows[i]["oct_sites"]["1"][0]))
    front = [
        next(i for i in order if groups[i] == c and y[i] == l)
        for c in centers
        for l in (0, 1)
    ]
    with ProcessPoolExecutor(10) as pool:
        for j, _ in enumerate(
            pool.map(read, front + [i for i in order if i not in front])
        ):
            if j % 10 == 0:
                print(j, time.ctime(), flush=True)
