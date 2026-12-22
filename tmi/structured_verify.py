"""Independent sanity checks for historical and current scores; numeric telemetry only."""

from structured_screen import (
    np,
    pd,
    centers,
    y,
    groups,
    expit,
    roc_auc_score,
    CORE,
    SEEDS,
    get,
    D,
)
from structured_base import stage, Path, os
from phys_eval import stats


def verify():
    base = pd.read_csv(D / "baseline_reproduction.csv").set_index("method")
    ref = Path(os.environ.get("JEV_OCT_BASE", "../../predict_1222/tmi/private/data"))
    out = []
    for c in centers:
        ids = np.flatnonzero(groups == c)
        with np.load(ref / f"{c}_outer.npz") as f:
            np.testing.assert_array_equal(f["te"], ids)
            oct_ = f["oct"]
            b = f["b"][ids]
        with np.load(stage(204) / "private/runs" / c / "G4.npz") as f:
            np.testing.assert_array_equal(f["test"], ids)
            pale = f["full_logits"]
        for j, seed in enumerate(SEEDS):
            d = get(c, "outer", "ABMIL", seed)
            np.testing.assert_allclose(b, d["prior"], atol=1e-5)
            for k, z in [("oct", oct_[j]), ("pale", pale[j]), ("prior", b)]:
                out.append(
                    dict(
                        method=k,
                        center=c,
                        seed=seed,
                        **stats(y[ids], expit(z.astype(float))),
                    )
                )
    frame = pd.DataFrame(out)
    for k, a in frame.groupby("method"):
        assert abs(base.loc[k, "auc"] - a.auc.mean()) < 1e-6
    frame.to_csv(D / "archive_replay.csv", index=False)
    d = pd.read_csv(D / "detail.csv")
    assert not d.duplicated(["center", "seed", "method"]).any()
    assert d.groupby("method").size().eq(15).all()
    s = pd.read_csv(D / "summary.csv").set_index("method")
    np.testing.assert_allclose(d.groupby("method").auc.mean(), s.auc.sort_index())
    p = pd.read_csv(D / "paired_bootstrap.csv")
    for a in p.itertuples():
        if a.method != "interaction":
            assert abs(a.delta - s.loc[a.method, "auc"] + s.loc[a.ref, "auc"]) < 1e-8
    assert (p.holm >= p.p - 1e-10).all()
    assert pd.read_csv(D / "sampling_intervention.csv").recompute_error.max() < 1e-6
    print(
        "PASS historical replays, treatment estimates, Holm tests and finite sampling"
    )


def gpu():
    d = pd.read_csv(
        "private/gpu.csv",
        header=None,
        names=["stamp", "gpu", "uuid", "util", "mib", "watts"],
        skipinitialspace=True,
    )
    d["stamp"] = pd.to_datetime(d.stamp)
    logs = []
    for g, f in d.groupby("gpu"):
        f = f[f.mib > 300]
        logs.append(
            dict(
                gpu=g,
                first=f.stamp.min(),
                last=f.stamp.max(),
                samples=len(f),
                peak_mib=f.mib.max(),
                mean_util=f.util.mean(),
                peak_util=f.util.max(),
                active_samples=(f.util > 0).sum(),
                reserved_hours=f.stamp.diff().dt.total_seconds().clip(0, 3).sum()
                / 3600,
                utilization_hours=(
                    f.util * f.stamp.diff().dt.total_seconds().clip(0, 3)
                ).sum()
                / 360000,
            )
        )
    pd.DataFrame(logs).to_csv(D / "gpu_usage.csv", index=False)


if __name__ == "__main__":
    verify()
    gpu()
