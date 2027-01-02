"""Independent consistency checks on the aggregate tables. No patient data needed."""

from pathlib import Path

import numpy as np
import pandas as pd

D = Path("results/reference_v1")


def read(stem):
    df = pd.read_csv(D / f"{stem}.csv")
    assert len(df) and not df.isna().any().any()
    assert np.isfinite(df.select_dtypes("number")).all().all()
    for key, v in df.select_dtypes("object").items():
        assert key in {
            "method",
            "center",
            "ref",
            "metric",
            "family",
            "subset",
            "kind",
            "held1",
            "held2",
            "phase",
        }
        assert v.str.fullmatch("[A-Za-z0-9_]+").all()
    return df


def run():
    paths = list(D.glob("*.csv"))
    for f in paths:
        read(f.stem)
    assert len(paths) == 21
    t = read("training_audit")
    assert len(t) == 288 and t.parameters.nunique() == 1 and t.min_grad.min() > 0
    assert t.reference_max_error.max() < 1e-5
    assert t.groupby(["gpu"]).size().tolist() == [144, 144]
    print(t.groupby("gpu").agg({"train_s": "sum", "peak_mib": "max", "steps": "sum"}))
    for kind, n, pos, k in [("source", 984, 303, 5), ("external", 972, 235, 3)]:
        d = read(kind + "_detail")
        assert (
            len(d) == k * 3 * 7 and not d.duplicated(["method", "center", "seed"]).any()
        )
        assert (
            set(d.seed) == {17, 29, 43}
            and d.groupby(["method", "seed"]).n.sum().eq(n).all()
        )
        assert d.groupby(["method", "seed"]).positives.sum().eq(pos).all()
        assert (d[["auc", "ap", "brier", "se", "sp", "ece"]].to_numpy() >= 0).all()
        assert (d[["auc", "ap", "brier", "se", "sp", "ece"]].to_numpy() <= 1).all()
        stat = read(kind + "_summary").set_index("method")
        agg = d.groupby("method")[stat.columns.intersection(d.columns)].mean()
        np.testing.assert_allclose(agg, stat.loc[agg.index, agg.columns], atol=1e-8)
        prev = "common" if kind == "source" else "external"
        old = pd.read_csv(f"results/pair_v1/{prev}_summary.csv").set_index("method")
        cols = ["auc", "ap", "brier", "nll", "se", "sp", "ece"]
        for m in ("FullVar", "clinical"):
            np.testing.assert_allclose(stat.loc[m, cols], old.loc[m, cols], atol=1e-6)
        for r in read(kind + "_paired").itertuples():
            np.testing.assert_allclose(
                r.delta, stat.at[r.method, r.metric] - stat.at[r.ref, r.metric]
            )
            assert r.p <= r.holm <= 1.0
    a = read("rendering_audit")
    assert (a.pages == 10 * a.stacks).all() and a.max_png_cache_error.max() < 1e-5
    paired = read("rendering_summary")
    z = paired[paired.kind == "translation"]
    assert z[~z.method.isin(["FullVar", "Shared"])].mae_logit.max() < 2e-5
    assert len(paired) == 36 and (paired.normalized >= 0).all()
    for r in read("rendering_paired").itertuples():
        p = paired[(paired.kind == r.kind) & (paired.subset == r.subset)].set_index(
            "method"
        )
        np.testing.assert_allclose(
            r.delta, p.at[r.method, r.metric] - p.at[r.ref, r.metric], atol=1e-10
        )
    d = read("rendering_whole_center")
    original = read("source_detail")
    idx = ["method", "seed"]
    v = d[(d.kind == "png") & (d.subset == "strict")].set_index(idx).sort_index()
    ref = (
        original[(original.center == "xiangyang") & (original.method != "clinical")]
        .set_index(idx)
        .sort_index()
    )
    assert (v.n == 344).all() and v.index.equals(ref.index)
    np.testing.assert_allclose(v[cols], ref[cols], atol=2e-6)
    print(
        "PASS",
        len(paths),
        "aggregate tables, reference recovery, contrasts, disjoint denominators",
    )


if __name__ == "__main__":
    run()
