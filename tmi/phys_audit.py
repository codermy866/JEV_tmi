import os

from PIL import Image
from scipy.ndimage import uniform_filter

from study import Path, centers, groups, np, pd, rows, y

D = Path(os.getenv("PHYS_OUT", "private/aggregate"))
D.mkdir(exist_ok=True, parents=True)


def corr(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.maximum(
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-8
    )


def representative():
    samples = []
    panels = []
    for c in centers:
        for label in [0, 1]:
            i = np.flatnonzero((groups == c) & (y == label))[0]
            seq = rows[i]["oct_sites"]["1"]
            stack = []
            for v in seq:
                p = v.replace(
                    os.environ["JEV_OLD_PREFIX"], os.environ["JEV_NEW_PREFIX"], 1
                )
                with Image.open(p) as f:
                    stack.append(
                        np.asarray(
                            f.convert("L").resize((112, 112), Image.Resampling.BOX)
                        )
                    )
            a = np.load(f"private/surface/{i}.npz")
            raw = np.stack(stack)
            panels.append(np.hstack(raw[[0, 4, 9]]))
            for name, x in [
                ("uncropped", raw),
                ("crop", a["raw"][:10]),
                ("depth", a["aligned"][:10]),
            ]:
                samples.append(
                    dict(
                        center=c,
                        coordinate=name,
                        adjacent=corr(
                            x[:-1].reshape(9, -1), x[1:].reshape(9, -1)
                        ).mean(),
                        intensity=x.mean(),
                    )
                )
    Image.fromarray(np.vstack(panels)).save("private/uncropped.png")
    pd.DataFrame(samples).groupby(["center", "coordinate"]).mean().to_csv(
        D / "representative.csv"
    )


def run():
    m = []
    lags = []
    sim = []
    meta = []
    for i, c in enumerate(groups):
        f = np.load(f"private/surface/{i}.npz")
        x = f["raw"].reshape(12, 10, 28, 28)
        a = f["aligned"].reshape(12, 10, 28, 28)
        sf = f["s"].reshape(12, 10, 16)
        q = f["metrics"]
        # cross-correlation on high-pass structure, common valid central region
        tmp = x - uniform_filter(x, (1, 1, 3, 3))
        shifts = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)])
        ref = tmp[:, :-1, 2:-2, 2:-2].reshape(108, -1)
        cr = np.stack(
            [
                corr(
                    ref, tmp[:, 1:, 2 + dy : 26 + dy, 2 + dx : 26 + dx].reshape(108, -1)
                )
                for dy, dx in shifts
            ]
        )
        shift = shifts[cr.argmax(0)]
        r = dict(
            zip(
                "brightness contrast texture saturation shallow middle deep surface_y surface_roughness confidence failure multiple_peaks".split(),
                q.mean(0),
            )
        )
        r.update(
            center=c,
            abs_surface_shift=np.abs(np.diff(sf, axis=1)).mean(),
            abs_dz_proxy=np.abs(shift[:, 0]).mean() * 8,
            abs_dx_proxy=np.abs(shift[:, 1]).mean() * 8,
            correlation_max=cr.max(0).mean(),
            signal_sd=q[:, 0].std(),
            texture_sd=q[:, 2].std(),
            weak_texture=(q[:, 2] < 3).mean(),
        )
        m.append(r)
        dims = f["dims"]
        meta.append(
            dict(
                center=c,
                width_min=dims[:, 0].min(),
                width_max=dims[:, 0].max(),
                height_min=dims[:, 1].min(),
                height_max=dims[:, 1].max(),
                bytes_png=dims[:, 2].sum(),
                frames=len(dims),
                with_png_tags=(f["tags"] != "").sum(),
                retained_area=(224 / 256) ** 2 * np.mean(dims[:, 1] / dims[:, 0]),
            )
        )
        v = np.load(f"private/region/{i}.npz")
        A = []
        for n in ["fixed", "aligned"]:
            h = v[n].reshape(12, 10, 16, 128).astype("f")
            h -= h.mean(2, keepdims=True)
            A.append(h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-8))
        for k in range(1, 10):

            def score(t):
                return corr(
                    t[:, :-k].reshape(12, 10 - k, -1), t[:, k:].reshape(12, 10 - k, -1)
                ).mean()

            tok = [(t[:, :-k] * t[:, k:]).sum(-1).mean() for t in A]
            lags.append(
                dict(
                    center=c,
                    lag=k,
                    crop=score(x),
                    aligned=score(a),
                    highpass=score(tmp),
                    token_fixed=tok[0],
                    token_depth=tok[1],
                )
            )
        record = dict(center=c)
        for n, t in zip(["fixed", "depth"], A):
            mat = t[:, :-1] @ t[:, 1:].swapaxes(-1, -2)
            record[n + "_same"] = np.diagonal(mat, axis1=-2, axis2=-1).mean()
            record[n + "_nearest"] = mat.max(-1).mean()
            record[n + "_reciprocal"] = (
                np.take_along_axis(mat.argmax(-2), mat.argmax(-1), axis=-1)
                == np.arange(16)
            ).mean()
        sim.append(record)
    af = (
        pd.DataFrame(meta)
        .groupby("center")
        .agg(
            dict(
                width_min="min",
                width_max="max",
                height_min="min",
                height_max="max",
                bytes_png="sum",
                frames="sum",
                with_png_tags="sum",
                retained_area="mean",
            )
        )
    )
    af["spacing"] = "unknown"
    af["speed"] = "unknown"
    af["direction"] = "file_index_only"
    af["flattening"] = "unknown"
    af.to_csv(D / "acquisition_metadata.csv")
    pd.DataFrame(m).groupby("center").mean().to_csv(D / "surface_alignment_metrics.csv")
    pd.DataFrame(lags).groupby(["center", "lag"]).mean().to_csv(
        D / "scan_distance_analysis.csv"
    )
    s = pd.DataFrame(sim)
    s.groupby("center").mean().to_csv(D / "local_structure_similarity.csv")
    rng = np.random.default_rng(321)
    diff = []
    for metric in ["same", "nearest", "reciprocal"]:
        draws = []
        for c in centers:
            sub = s[s.center == c]
            v = (sub["depth_" + metric] - sub["fixed_" + metric]).values
            draws.append(rng.choice(v, (2000, len(v))).mean(1))
        lo, hi = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
        diff.append(dict(proxy=metric, lo=lo, hi=hi))
    pd.DataFrame(diff).to_csv(D / "surface_pairs.csv", index=False)


if __name__ == "__main__":
    representative()
    run()
