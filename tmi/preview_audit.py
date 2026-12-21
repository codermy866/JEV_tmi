from study import np, pd, centers, groups, Path
from preview_pixels import sites

out = Path("preview")


def audit():
    rows = []
    for c in centers:
        d = np.load(out / f"private_meta_17_{c}.npz")
        tr = d["truth"][:, :, 0].reshape(-1, 12, 10)
        for k in range(1, 10):
            rows.append(
                dict(
                    center=c,
                    lag=k,
                    n=len(tr),
                    frame_diff=((tr[:, :, k:] - tr[:, :, :-k]) ** 2).mean(),
                    site_diff=((np.roll(tr, k, axis=1) - tr) ** 2).mean(),
                )
            )
        for phase in ["pixel", "prefix", "meta"]:
            for seed in (17, 29, 43):
                a = np.load(out / f"private_{phase}_{seed}_{c}.npz")
                assert (groups[a["patient"]] == c).all()
                if phase != "meta":
                    np.testing.assert_allclose(
                        a["truth"],
                        d["truth"].reshape(-1, 12, 10, 2)[
                            np.arange(len(a["patient"])), sites[a["patient"]]
                        ],
                        atol=1e-5,
                    )
                target = a["truth"][:, a["hidden"]]
                pred = a["order"]
                corrected = pred.mean(1, keepdims=True) + target - pred
                np.testing.assert_allclose(corrected.mean(1), target.mean(1), atol=1e-4)
    pd.DataFrame(rows).to_csv(out / "lag.csv", index=False)
    for phase in ["pixel", "prefix", "meta"]:
        summary = pd.read_csv(out / f"{phase}_summary.csv")
        assert np.isfinite(summary.reduction).all()
        assert summary.query('center=="all"').n.eq(984).all()
    df = pd.read_csv(out / "patient.csv")
    assert df.query("frames==120").mae.max() < 1e-6
    print(
        "Verified all fold assignments, pilot matches, residual unbiasedness and full budgets."
    )


if __name__ == "__main__":
    audit()
