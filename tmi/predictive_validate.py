"""Checks on aggregate releases only, without accessing individual images or predictions."""

import pandas as pd
import numpy as np
from pathlib import Path
import json, re

p = Path("private/aggregate")


def frame(f):
    return pd.read_csv(p / f"{f}.csv")


d = frame("detail")
s = frame("summary").set_index("method")
assert len(d) == 705 and len(s) == 47
assert d.groupby(["method", "center"]).size().eq(3).all()
for r in frame("paired").itertuples():
    assert abs(s.loc[r.method, "auc"] - s.loc[r.ref, "auc"] - r.delta) < 1e-10
np.testing.assert_allclose(d.groupby("method").auc.mean(), s.auc)
np.testing.assert_allclose(
    d.groupby(["method", "center"]).auc.mean().groupby(level=0).min(), s.worst_auc
)
h = frame("baseline_reproduction").set_index("method")
assert (
    h.loc[["ABMIL", "fullvar", "fv50", "weighted", "prior"], "difference"].abs().max()
    < 1e-7
)


def safe(x):
    if isinstance(x, dict):
        for k, v in x.items():
            safe(k)
            safe(v)
    if isinstance(x, list):
        assert len(x) <= 3
        for z in x:
            safe(z)
    if isinstance(x, str):
        assert re.fullmatch("[a-zA-Z0-9_]{1,36}|[0-9a-f]{64}", x), x


safe(json.loads((p / "selected_configs.json").read_text()))
for f in p.glob("*.csv"):
    df = pd.read_csv(f)
    assert not np.isinf(df.select_dtypes("number")).any().any()
    for k in df.select_dtypes("object"):
        assert k in [
            "condition",
            "method",
            "ref",
            "center",
            "phase",
            "name",
            "mask",
            "predict",
            "head",
            "pool",
            "loss",
            "train",
            "signal",
        ], (f, k)
        for v in df[k].dropna().unique():
            safe(v)
    assert not any(
        k in df.columns
        for k in [
            "patient",
            "key",
            "record",
            "id",
            "path",
            "prediction",
            "probability",
            "label",
            "age",
            "hpv",
            "tct",
        ]
    )
print(
    "PASS demographics excluded, aggregate labels, paired estimates, historical metrics and configuration inspection"
)
