"""Post-hoc replay of source LOCO FullVar scores. No fitting or external inputs."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from study import SEEDS, centers, groups, y

TAGS = ("projectedA", "jev", "visionfmB", "dinov2B")
OUT = Path("results/scan_replication")
SPLITS = {"interleaved": np.arange(10) % 2 == 0, "blocks": np.arange(10) < 5}


def site_scores(w, v, keep):
    # The original frame heads are independent, so the full attention
    # denominator cancels when renormalized over these five frames.
    mass = w[:, :, keep]
    return np.sum(mass * v[:, :, keep], axis=2) / mass.sum(2)


def verify(a, b):
    """Select on a, evaluate the same site on b relative to its 11 peers."""
    i = a.argmax(1)
    assert ((a == a.max(1, keepdims=True)).sum(1) == 1).all()
    top = b[np.arange(len(b)), i]
    contrast = top - (b.sum(1) - top) / 11
    wins = (b < top[:, None]).sum(1)
    ties = (b == top[:, None]).sum(1) - 1
    return contrast, (2 * wins + ties) / 22


def readouts(a, b):
    ab, ra = verify(a, b)
    ba, rb = verify(b, a)
    own = (verify(a, a)[0] + verify(b, b)[0]) / 2
    cross = (ab + ba) / 2
    # For unique maxima, cross equals own minus the two switching gaps.
    row = np.arange(len(a))
    gap = (a.max(1) - a[row, b.argmax(1)] + b.max(1) - b[row, a.argmax(1)])
    np.testing.assert_allclose(own - cross, 6 * gap / 11, atol=1e-12)
    assert (gap >= -1e-12).all()
    return dict(hit=(a.argmax(1) == b.argmax(1)).astype(float),
                cross=cross, own=own, rank=(ra + rb) / 2)


def replay(tag, seed, ref):
    with np.load(f"private/j/{tag}_R4_{seed}.npz") as data:
        w, v, off = (data[k].astype(float) for k in ("w", "v", "o"))
    assert w.shape == v.shape == (984, 12, 10) and off.shape == (984,)
    assert np.isfinite(v).all() and (w > 0).all()
    np.testing.assert_allclose(w.sum((1, 2)), 1, atol=1e-5)
    full = off + (w * v).sum((1, 2))
    for c in centers:
        m = groups == c
        r = ref.loc[tag, seed, c]
        np.testing.assert_allclose(roc_auc_score(y[m], full[m]), r.auc, atol=1e-7)
        nll = np.logaddexp(0, (1 - 2 * y[m].astype(float)) * full[m]).mean()
        np.testing.assert_allclose(nll, r.nll, atol=1e-7)
    return {k: readouts(site_scores(w, v, mask), site_scores(w, v, ~mask))
            for k, mask in SPLITS.items()}


def weights(n, rng):
    counts = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    return np.vstack([np.ones(n), counts]) / n


def stats(scores, c, rng):
    pos, neg = (groups == c) & (y == 1), (groups == c) & (y == 0)
    p, q = weights(pos.sum(), rng), weights(neg.sum(), rng)
    result = {}
    for split in SPLITS:
        def stack(key):
            return np.stack([r[split][key] for r in scores])

        rate = stack("hit").mean(0)
        hit_p, hit_n = p @ rate[pos], q @ rate[neg]
        hit = (hit_p * pos.sum() + hit_n * neg.sum()) / (pos.sum() + neg.sum())
        t = {"hit": hit, "hit_pos": hit_p, "hit_neg": hit_n, "hit_gap": hit_p-hit_n}
        for k in ("cross", "own", "rank"):
            s = stack(k)
            d = s[:, pos, None] - s[:, None, neg]
            wins = ((d > 0) + 0.5 * (d == 0)).mean(0)
            t[k + "_auc"] = ((p @ wins) * q).sum(1)
            np.testing.assert_allclose(t[k + "_auc"][0],
                np.mean([roc_auc_score(y[groups == c], f[groups == c]) for f in s]))
        t["cross_minus_own_auc"] = t["cross_auc"] - t["own_auc"]
        result[split] = pd.DataFrame(t)
    result["interleaved_minus_blocks"] = result["interleaved"] - result["blocks"]
    return result


def main():
    assert len(y) == 984 and y.sum() == 303 and len(centers) == 5
    ref = pd.read_csv("results/jacobian_subspace_final/detail.csv")
    ref = ref[ref.m == "R4"].set_index(["tag", "s", "c"], verify_integrity=True)
    rows = []
    for tag in TAGS:
        scores = [replay(tag, s, ref) for s in SEEDS]
        rng = np.random.default_rng(8223)
        by_center = {c: stats(scores, c, rng) for c in centers}
        by_center["macro"] = {k: sum(r[k] for r in by_center.values()) / len(centers)
                              for k in next(iter(by_center.values()))}
        for c, tables in by_center.items():
            for split, table in tables.items():
                for k, v in table.items():
                    low, high = np.quantile(v.iloc[1:], [.025, .975])
                    rows.append(dict(tag=tag, center=c, split=split, metric=k,
                                     estimate=v.iloc[0], low=low, high=high))
    df = pd.DataFrame(rows)
    assert len(df) == 4 * 6 * 3 * 8 and np.isfinite(df.iloc[:, 4:]).all().all()
    assert not df.duplicated(["tag", "center", "split", "metric"]).any()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "audit.csv"
    if dest.exists():
        pd.testing.assert_frame_equal(pd.read_csv(dest), df, atol=1e-10, rtol=1e-10)
    else:
        df.to_csv(dest, index=False, mode="x")
    print(df[(df.center == "macro") & (df.split == "interleaved")].to_string(index=False))


if __name__ == "__main__":
    main()
