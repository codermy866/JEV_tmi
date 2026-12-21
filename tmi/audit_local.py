import os
from study import *
import re, hashlib, collections

p = stage(196).parent / "197_rime_jev_20261012/private"
load = lambda path: json.loads(path.read_text())
h = load(p / "FRAME_IMAGE_HASHES.json")
f = load(p / "FRAME_INPUTS.json")
a = load(p / "PACKED_FRAME_INDEX.json")
cfg = load(p.parent / "INPUT_LOCK.json")
meta = load(p.parent / "FEATURE_MANIFEST.json")
assert len(keys) == 984 and y.sum() == 303 and len(a) == 118080
seen = collections.defaultdict(list)
dups = 0
for i, r in enumerate(rows):
    u = f[keys[i]]
    assert u["center"] == groups[i] and len(r["oct_sites"]) == 12
    ss = []
    for s in range(12):
        seq = r["oct_sites"][str(s + 1)]
        assert len(seq) == 10 and seq == u["oct_sites"][str(s + 1)]
        for t, path in enumerate(seq):
            path = Path(
                path.replace(
                    os.getenv("JEV_OLD_PREFIX", "/"),
                    os.getenv("JEV_NEW_PREFIX", "/"),
                    1,
                )
            )
            m = re.search(r"[sS](\d+)[_-](\d+)$", path.stem)
            assert int(m[2]) == t + 1
            if not t:
                ss.append(int(m[1]))
            assert int(m[1]) == ss[-1]
            sha = h[str(path)]
            seen[sha].append((i, s, t))
            b = a[120 * i + s * 10 + t]
            identity = dict(
                image_sha256=sha,
                revision=cfg["bundle_revision"],
                template="independent_slot0_reread_v1",
                preprocess="ResizeShortest256CenterCrop224",
            )
            assert (b["patient"], b["site"], b["frame"]) == (i, s, t) and b[
                "cache"
            ] == hashlib.sha256(
                json.dumps(identity, sort_keys=True).encode()
            ).hexdigest() + ".npz"
    dups += len(set(ss)) < 12
rep = [x for x in seen.values() if len(x) > 1]
print(
    "unique",
    len(seen),
    "repeat_groups",
    len(rep),
    "same_site",
    sum(len(set(x[:2] for x in g)) < len(g) for g in rep),
    "cross_patient",
    sum(len(set(x[0] for x in g)) > 1 for g in rep),
    "cross_center",
    sum(len(set(groups[x[0]] for x in g)) > 1 for g in rep),
    "duplicate_site_number_patients",
    dups,
    flush=True,
)
for name, k in [
    ("frame_hidden.npy", "packed"),
    ("frame_mask.npy", "mask"),
    ("PACKED_FRAME_INDEX.json", "index"),
]:
    with open(p / name, "rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(2**24), b""):
            digest.update(chunk)
        assert digest.hexdigest() == meta[k + "_sha256"]
assert np.load(p / "frame_mask.npy").all()
if Path("private_colpo.npy").exists():
    raise FileExistsError("Use a clean working directory")
colposcopy()
if os.getenv("JEV_REFERENCE_COLPO"):
    np.testing.assert_array_equal(
        np.load("private_colpo.npy"), np.load(os.environ["JEV_REFERENCE_COLPO"])
    )
print("PASS mapping, hashes, clinical offset inputs")
