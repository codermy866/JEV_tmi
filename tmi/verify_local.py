from study import *
from spatial import METHODS

mode = sys.argv[1]
p = Path("private/spatial_" + mode)
ms = METHODS if mode == "full" else ["ABMIL", "swap", "adjswap", "weighted", "shuffled"]
seeds = [17, 29, 43] if mode == "full" else [17]
settings = ["full120"] + [
    a + str(k) for a in ["random", "uniform", "block", "gap"] for k in [36, 48, 72]
]
for c in centers:
    ids = np.where(groups == c)[0]
    for m in ms:
        for seed in seeds:
            with np.load(p / f"private_{c}_{seed}_{m}.npz") as d:
                assert np.array_equal(d["idx"], ids) and np.array_equal(d["y"], y[ids])
                assert (
                    d["delta"].shape == (len(ids), 12, 55)
                    and np.isfinite(d["delta"]).all()
                )
                for a in settings:
                    x = d[a]
                    assert (
                        x.shape
                        == (1 if a.startswith(("full", "uniform")) else 20, len(ids))
                        and ((x >= 0) & (x <= 1)).all()
                    )
            if mode == "full" and seed == 17:
                old = Path("private/spatial_pilot") / f"private_{c}_{seed}_{m}.npz"
                if old.exists():
                    with np.load(old) as a, np.load(p / old.name) as b:
                        assert all(np.allclose(a[k], b[k], atol=1e-5) for k in a.files)
for name, n in [
    ("summary", len(ms) * 13),
    ("detail", len(ms) * 13 * 5 * len(seeds)),
    ("paired", (len(ms) - 1) * 5),
] + [("lag_" + c, 18) for c in centers]:
    df = pd.read_csv(p / (name + ".csv"))
    assert len(df) == n and np.isfinite(df.select_dtypes("number")).all().all()
print("PASS", mode, len(ms) * len(seeds) * 5, "runs", len(y), "patients")
