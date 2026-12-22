"""Redacted device timeline and aggregate export validation."""

from pathlib import Path
import pandas as pd
import numpy as np
import json, re

d = Path("results/structured")
x = pd.read_csv(
    "private/gpu.csv",
    header=None,
    names=["time", "gpu", "uuid", "utilization", "mib", "watts"],
    skipinitialspace=True,
)
x["minute"] = pd.to_datetime(x.time).dt.floor("min")
x.groupby(["minute", "gpu"]).agg(
    samples=("utilization", "size"),
    util_mean=("utilization", "mean"),
    util_peak=("utilization", "max"),
    peak_mib=("mib", "max"),
    mean_power=("watts", "mean"),
).to_csv(d / "gpu_timeline.csv")
for f in d.glob("*.csv"):
    a = pd.read_csv(f)
    assert not set(a.columns) & set(
        "patient patient_id id path age tct hpv key uuid pid".split()
    )
    assert not np.isinf(a.select_dtypes("number")).any().any(), f
    if f.name == "novelty_matrix.csv":
        continue
    for k in a.select_dtypes("object"):
        assert (
            k
            in "method name seed outer held ref center test status kind phase first last minute case implementation source head layer".split()
        ), (f, k)
        for v in a[k].dropna().unique():
            assert re.fullmatch("[a-zA-Z0-9_+. :\\-]+", str(v)), (f, k, v)


def safe(x):
    if isinstance(x, dict):
        for k, v in x.items():
            safe(k)
            safe(v)
    if isinstance(x, list):
        for v in x:
            safe(v)
    if isinstance(x, str):
        assert re.fullmatch("[a-zA-Z0-9_+.]+", x)


for f in d.glob("*.json"):
    safe(json.loads(f.read_text()))
print("PASS aggregate privacy and finiteness checks")
