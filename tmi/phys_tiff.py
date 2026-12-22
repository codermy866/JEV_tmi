import os
import warnings

from PIL import Image

from study import Path, centers, groups, np, pd, rows

warnings.filterwarnings("ignore", message="Corrupt EXIF data.*")
files = {}
for p in Path(os.environ["JEV_TIFF_ROOT"]).rglob("*"):
    if p.suffix.lower() in (".tif", ".tiff"):
        files.setdefault(p.stem, []).append(p)
print("tiff names", len(files), flush=True)
audit = []
order = []
for c in centers:
    pairs = []
    for i in np.flatnonzero(groups == c):
        for seq in rows[i]["oct_sites"].values():
            k = Path(seq[0]).stem.rsplit("_", 1)[0]
            if k in files:
                pairs.append((files[k][0], seq))
    print(c, len(pairs), flush=True)
    for p, seq in sorted(pairs)[:: max(1, len(pairs) // 12)][:12]:
        im = Image.open(p)
        tags = im.tag_v2
        pages = []
        targets = []
        for j, raw in enumerate(seq):
            try:
                im.seek(j)
                t = np.array(im.convert("L"))
                png = np.asarray(
                    Image.open(
                        raw.replace(
                            os.environ["JEV_OLD_PREFIX"],
                            os.environ["JEV_NEW_PREFIX"],
                            1,
                        )
                    ).convert("L")
                )
                r = t.shape[0]
                d = png.shape[0] - r
                if d < 0 or png.shape[1] != t.shape[1]:
                    raise ValueError()
                err = [
                    np.abs(png[k : k + r : 6, ::6].astype(float) - t[::6, ::6]).mean()
                    for k in range(d + 1)
                ]
                k = int(np.argmin(err))
                x = png[k : k + r]
                pages.append(t[::3, ::3].flatten())
                targets.append(x[::3, ::3].flatten())
                audit.append(
                    dict(
                        center=c,
                        page=j + 1,
                        height=r,
                        width=t.shape[1],
                        offset=k,
                        exact=np.array_equal(t, x),
                        mae=np.abs(t.astype(float) - x).mean(),
                        cor=np.corrcoef(t.ravel(), x.ravel())[0, 1],
                        orientation=tags.get(274),
                        resolution_tag=282 in tags,
                    )
                )
            except Exception as e:
                print("page failure", j, type(e).__name__, flush=True)
                break
        if len(pages) == 10:
            cor = np.corrcoef(np.stack(pages + targets))[:10, 10:]
            for u, v in enumerate(cor.argmax(1)):
                if u != v:
                    print(
                        "off diagonal",
                        u,
                        v,
                        cor[u, u],
                        cor[u, v],
                        "same PNG",
                        np.array_equal(targets[u], targets[v]),
                        "same TIFF",
                        np.array_equal(pages[u], pages[v]),
                    )
            order.append(
                dict(
                    center=c,
                    pages=len(pages),
                    order_hits=(cor.argmax(1) == np.arange(10)).sum(),
                    diagonal=cor.diagonal().mean(),
                    off_diagonal=cor[~np.eye(10, dtype=bool)].mean(),
                )
            )
if order:
    out = Path(os.getenv("PHYS_OUT", "private/aggregate"))
    out.mkdir(exist_ok=True, parents=True)
    stats = (
        pd.DataFrame(order)
        .groupby("center")
        .agg(
            {
                "pages": ["count", "min", "max"],
                "order_hits": "sum",
                "diagonal": "mean",
                "off_diagonal": "mean",
            }
        )
    )
    stats.columns = [
        "stacks",
        "checked_min",
        "checked_max",
        "best_page_hits",
        "mean_same",
        "mean_other",
    ]
    stats.to_csv(out / "tiff_order.csv")
    print(stats.to_string())
if audit:
    df = pd.DataFrame(audit)
    df.to_csv("private/tiff_order_check.csv", index=False)
    print(df.describe().to_string())
