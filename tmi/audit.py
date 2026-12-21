"""Validate aggregate and patient-level invariants before building the release."""

from study import np, pd, centers, y, SEEDS, unique, expit, B, Path, stage, json
from benchmark import digest, cohort
from attention import trace
from metrics import data

assert len(y) == 984 and sum(y) == 303 and unique.sum() == 967
assert len(data) == 44
assert len(pd.read_csv("advanced_runs.csv")) == 2 * 3 * len(B) * 7
assert len(pd.read_csv("attention_runs.csv")) == 39 * 30 * 7
assert len(pd.read_csv("thresholds.csv")) == 5 * 5 * 3
assert len(pd.read_csv("matched.csv")) == 8 * 7
assert len(pd.read_csv("finite_summary.csv")) == 79 * 2
assert len(pd.read_csv("summary.csv")) == (40 * 9 + 4) * 2
source_hashes = {str(cohort): digest(cohort)}
for outer in centers:
    for held in [*centers, "outer"]:
        if held == outer:
            continue
        path = stage(200) / "private/fold_features" / outer / (held + ".joblib")
        source_hashes[str(path)] = digest(path)
    with np.load(f"private/att_{outer}.npz") as f:
        for r, seed in enumerate(SEEDS):
            ix, z, w, v = trace(outer, "outer", seed, 0, "balanced")
            np.testing.assert_allclose(
                expit(z[-1]), data["ABMIL"][0, r, -1, ix], atol=2e-6
            )
            for mode in ["balanced", "random", "repeat"]:
                actual = f[mode + "_dual0.05"]
                assert np.isin(actual[3], np.arange(12, 121, 12)).all()
                for rep in range(10):
                    _, z, _, _ = trace(outer, "outer", seed, rep, mode)
                    vals = actual[:, 10 * r + rep]
                    idx = vals[3].astype(int) // 12 - 1
                    np.testing.assert_allclose(vals[0], z[idx, np.arange(len(ix))])
                    np.testing.assert_allclose(vals[1], z[-1])
                    assert ((vals[0] >= vals[2]) == (vals[1] >= vals[2]))[
                        vals[4].astype(bool)
                    ].all()
                    assert (
                        abs(expit(vals[0]) - expit(vals[1]))[vals[4].astype(bool)]
                        <= 0.0500001
                    ).all()

for path in (stage(201) / "vendor/RRT-MIL/modules").glob("*.py"):
    source_hashes[str(path)] = digest(path)
for path in [
    stage(196) / "private/CACHE_INDEX.json",
    stage(204) / "private/P1_UNIQUE_COMMON_ELIGIBLE.npy",
    Path("private_colpo.npy"),
]:
    source_hashes[str(path)] = digest(path)
for name in [
    "advanced",
    "matched",
    "at30_and_stop",
    "attention",
    "finite_summary",
    "thresholds",
]:
    frame = pd.read_csv(name + ".csv")
    assert (
        frame[["auc", "ap", "nll", "brier", "ece", "sensitivity", "specificity"]]
        .notna()
        .all()
        .all()
    )
    for key in ["auc", "ap", "brier", "ece", "sensitivity", "specificity"]:
        assert frame[key].between(0, 1).all()
Path("source_hashes.json").write_text(json.dumps(source_hashes, indent=2))
print(
    "Passed split counts, prior replay, threshold conditional guarantees and 450 stopping trajectory batches."
)
