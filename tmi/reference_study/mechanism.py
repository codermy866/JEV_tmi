"""Paired rendering stress on one held-out source hospital with verified raw data."""

import time

import numpy as np
import pandas as pd
from scipy.special import expit

from .report import cuts, effect, metrics, read, sample, write
from .train import ARMS, P, b, seeds


def audit():
    items = []
    for f in (P / "encoded40").glob("[0-9]*.npz"):
        with np.load(f) as d:
            assert d["diag"].shape == (len(d["site"]), 10)
            items.append(
                {k: d[k] for k in ("hits", "valid", "strict", "diag", "mae", "err")}
            )
    assert len(items) == 342
    a = {k: np.concatenate([r[k] for r in items]) for k in items[0] if k != "err"}
    assert len(a["valid"]) == 1240
    rows = []
    for mode in ("strict", "valid"):
        idx = a[mode]
        vals = a["diag"][idx].flatten()
        rows.append(
            {
                "subset": mode,
                "candidates": 1240,
                "readable": a["valid"].sum(),
                "stacks": idx.sum(),
                "pages": len(vals),
                "diagonal_hits": a["hits"][idx].sum(),
                "mean_correlation": vals.mean(),
                "min_correlation": vals.min(),
                "mean_rgb_mae": a["mae"][idx].mean(),
                "max_png_cache_error": max(float(q["err"]) for q in items),
            }
        )
    write(pd.DataFrame(rows), "rendering_audit")


def measure(y, w, o, base, v, ts):
    # Always use the original working point for each frozen learner.
    f, changed = o + base, o + v
    delta = v - base
    loss = np.logaddexp(0, (1 - 2 * y) * changed) - np.logaddexp(0, (1 - 2 * y) * f)
    a = w.astype(float) / len(y)
    pos, neg = y == 1, y == 0
    sd = np.sqrt(np.maximum(a @ (base**2).T - (a @ base.T) ** 2, 0))
    assert sd.min() > 1e-6
    raw = a @ np.abs(delta).T
    flips = np.mean(
        [
            ((x >= t[:, None]) != (z >= t[:, None])) * w
            for x, z, t in zip(f, changed, ts, strict=True)
        ],
        axis=0,
    )
    return {
        "mean_logit": a @ delta.mean(0),
        "mae_logit": raw.mean(1),
        "oct_sd": sd.mean(1),
        "normalized": (raw / sd).mean(1),
        "mae_probability": a @ abs(expit(changed) - expit(f)).mean(0),
        "delta_nll": a @ loss.mean(0),
        "flip": flips.sum(1) / len(y),
        "delta_pos": w[:, pos] @ delta[:, pos].mean(0) / sum(pos),
        "delta_neg": w[:, neg] @ delta[:, neg].mean(0) / sum(neg),
        "delta_nll_pos": w[:, pos] @ loss[:, pos].mean(0) / sum(pos),
        "delta_nll_neg": w[:, neg] @ loss[:, neg].mean(0) / sum(neg),
    }


def run():
    audit()
    c = "xiangyang"
    summary, ci, paired, whole = [], [], [], []
    for mode in ("strict", "valid"):
        with np.load(P / f"paired_{mode}.npz") as d:
            idx = d["ids"]
            assert np.array_equal(idx, np.flatnonzero(b.groups == c))
            mask = d["mask"]
            sel = mask.any(1)
            assert sel.any()
            labels = b.y[idx].astype(int)
            y = labels[sel]
            w = sample(y, 101)
            draws = {}
            for m in ARMS:
                off, orig = read(c, "outer", m)
                ts = cuts(c, m)
                z = d[m].astype(float)
                np.testing.assert_allclose(orig, z[:, 0], atol=2e-5)
                np.testing.assert_allclose(z[:, 0, ~sel], z[:, 1, ~sel], atol=2e-5)
                for j, kind in enumerate(("png", "tiff", "translation", "residual")):
                    info = {"method": m, "subset": mode, "kind": kind}
                    for k, s in enumerate(seeds):
                        whole.append(
                            dict(
                                **info,
                                seed=s,
                                n=len(idx),
                                **metrics(labels, off[k] + z[k, j], ts[k, 0]),
                            )
                        )
                    if j == 0:
                        continue
                    vals = measure(y, w, off[:, sel], z[:, 0, sel], z[:, j, sel], ts)
                    draws[m, kind] = vals
                    summary.append(
                        dict(
                            **info,
                            n=int(sel.sum()),
                            positives=y.sum(),
                            stacks=mask.sum(),
                            fraction_changed=mask[sel].mean(),
                            translation_energy=d["energy"][sel].mean(),
                            **{key: v[0] for key, v in vals.items()},
                        )
                    )
                    for metric, v in vals.items():
                        lo, hi = np.quantile(v[1:], [0.025, 0.975])
                        ci.append(
                            dict(**info, metric=metric, value=v[0], low=lo, high=hi)
                        )
            for kind in ("tiff", "translation", "residual"):
                for k, v in draws["Center", kind].items():
                    delta = v - draws["FullVar", kind][k]
                    paired.append(
                        dict(
                            subset=mode,
                            kind=kind,
                            **effect("Center", "FullVar", k, delta),
                        )
                    )
        print(time.ctime(), mode, "checked", sel.sum(), flush=True)
    write(pd.DataFrame(summary), "rendering_summary")
    write(pd.DataFrame(ci), "rendering_intervals")
    write(pd.DataFrame(paired), "rendering_paired")
    write(pd.DataFrame(whole), "rendering_whole_center")


if __name__ == "__main__":
    run()
