"""Validate archived released candidate order and label-free image cache identities."""

from study import json, keys, np, stage, Path, groups, centers
from benchmark import archived
from scipy.special import expit
from transformers import AutoTokenizer


def run():
    p = Path(
        json.loads(
            (stage(196).parent / "197_rime_jev_20261012/INPUT_LOCK.json").read_text()
        )["model_bundle"]
    )
    files = set(
        json.loads((p / "model.safetensors.index.json").read_text())[
            "weight_map"
        ].values()
    )
    assert all((p / f).stat().st_size for f in files)
    assert (p / "adapter_vllm/adapter_model.safetensors").stat().st_size
    h = json.loads((p / "adapter_vllm/decision_head.json").read_text())
    l, r = h["slots"]["ranges"]["noul"]
    assert h["slots"]["verbalizers"][l:r] == ["false", "true"]
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    assert [tok.encode(s, add_special_tokens=False)[0] for s in ["false", "true"]] == h[
        "verbalizer_ids"
    ][l:r]
    print(
        "native",
        len(files),
        h["verbalizer_ids"][l:r],
        json.loads((p / "calibration.json").read_text())["per_kind"]["noul"],
    )
    a = json.loads((stage(196) / "private/CACHE_INDEX.json").read_text())
    v = []
    konly = []
    for k in keys:
        with np.load(a[k]["path"]) as d:
            assert d["hidden"].shape == (2, 5120) and np.isfinite(d["hidden"]).all()
            v.append(d["q"][0])
            konly.append(d["only_k"][0])
            assert np.allclose(
                d["A"] - d["I"],
                d["only_o"] + d["only_k"] - 2 * (d["q"] - d["A"]),
                atol=1e-4,
            )
    np.testing.assert_allclose(konly, np.load("private_colpo.npy"))
    assert len(v) == 984 and np.isfinite(v).all()
    for c in centers:
        with np.load(stage(204) / "private/runs" / c / "G4.npz") as f:
            ix = np.flatnonzero(groups == c)
            np.testing.assert_array_equal(ix, f["test"])
            np.testing.assert_allclose(
                expit(f["full_logits"]).mean(0), archived("B0")[ix]
            )
    np.save("private/candidate.npy", v)
    print("PASS identities, joint states, colposcopy isolation, B0 replay")


if __name__ == "__main__":
    run()
