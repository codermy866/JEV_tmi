"""Reconstruct per-token footprint in native PNG coordinates, before contextual attention."""

import numpy as np
from cov_math import OUT, WIN, LAY, mass
import pandas as pd


def geometry(box):
    # x0,y0,x1,y1 per projected cell. Rectangular masks are in the 96px resized plane.
    rows = []
    for j, (l, t, r, b) in enumerate(box):
        height = b - t
        top = 0
        bottom = 96
        if j == 7:
            nh = round(height * 96 / (r - l))
            top = round((96 - nh) / 2)
            bottom = top + nh
        row = []
        for y in range(3):
            for x in range(3):
                y1, y2 = np.clip([32 * y, 32 * (y + 1)], top, bottom)
                row.append(
                    [
                        l + (r - l) * x / 3,
                        t + height * (y1 - top) / (bottom - top),
                        l + (r - l) * (x + 1) / 3,
                        t + height * (y2 - top) / (bottom - top),
                    ]
                )
        rows.append(row)
    return np.array(rows)


def audit():
    seen = {}
    for i in range(984):
        with np.load(f"private/views/{i}.npz") as f:
            box = f["box"]
            for b in box:
                seen.setdefault(b[6, 3], b)
    records = []
    for height, b in seen.items():
        g = geometry(b)
        mask = np.ones((10, 96, 96), dtype=bool)
        a = int(256 * 1200 / height)
        l = round((a - 224) / 2)
        mask[8, 6:90, round(96 * l / a) : round(96 * (l + 224) / a)] = False
        mask[9, 6:90, 4:92] = False
        nh = round(height * 96 / 1200)
        top = round((96 - nh) / 2)
        mask[7, :top] = False
        mask[7, top + nh :] = False
        np.savez(f"private/geometry_{int(height)}.npz", footprint=g, visible=mask)
        for layout in LAY:
            count = np.zeros(1200)
            for j in layout:
                count[int(b[j, 0]) : int(b[j, 2])] += 1
            assert count.min() == 1
            area = []
            for j in layout:
                for l, t, r, bottom in g[j]:
                    area.append(
                        (1 / count[round(l) : round(r)]).sum()
                        * (bottom - t)
                        / (1200 * height)
                    )
            np.testing.assert_allclose(
                np.array(area).reshape(3, 3, 3).sum(1).flatten(),
                mass([WIN[j] for j in layout]),
            )
            records.append(
                dict(
                    height=height,
                    layout=layout[-1],
                    visible=(count > 0).mean(),
                    overlap=(count > 1).mean(),
                    mass=sum(area),
                    crop_fraction=(b[5, 2] - b[5, 0])
                    * (b[5, 3] - b[5, 1])
                    / (height * 1200),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "footprints.csv", index=False)


if __name__ == "__main__":
    audit()
