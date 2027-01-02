"""Read-only check of previously audited transfer features and registry alignment."""
import hashlib
import json
import os
import numpy as np
from transport.audit import cohort
from transport.pages import P as OLD
from .train import P


def run():
    os.umask(0o077)
    assert (OLD/"audit.ok").is_file()
    rec,rev = cohort()
    digests = set(np.concatenate([np.load(OLD/"hash"/f"{i}.npy") for i in range(984)]))
    seen = {}
    with np.load(OLD/"subsets.npz") as masks:
        n = masks["n"]
        assert n.sum() == 90166
        for i,row in enumerate(rec):
            sig = hashlib.sha256(json.dumps([row["patient_key"],row["oct_images"]],
                                sort_keys=True).encode()).hexdigest()
            with np.load(OLD/"features"/f"{i}.npz") as z,np.load(OLD/"pixels"/f"{i}.npz") as x:
                assert sig == z["signature"].item() == x["signature"].item()
                assert z["revision"].item()==rev
                assert z["digest"].item()==hashlib.sha256(x["hash"].tobytes()).hexdigest()
                assert len(x["hash"])==n[i]
                for h in x["hash"]:
                    assert h not in digests and seen.setdefault(h,i)==i
                for k in ("site","page"):
                    np.testing.assert_array_equal(z[k],x[k])
                counts=np.bincount(z["site"],minlength=12)
                assert np.all(counts==10)==masks["full120"][i]
                assert np.all(counts==5)==masks["full60"][i]
                assert np.all(counts>0)==masks["complete12"][i]
                v=z["features"]
                assert v.shape==(n[i],5120) and np.isfinite(v).all()
    print("Checked cached registries, raw-page hash indices, feature mapping and masks for all",len(rec))
    (P/"recheck.ok").touch()


if __name__=="__main__":
    run()
