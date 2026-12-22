"""Assess correspondences separately from labels, using image contrast as a proxy."""

from phys_audit import D
from phys_global import F, T
from phys_local import CACHE, MATCH, maps, orders
from study import centers, groups, np, pd


@T.no_grad()
def run():
    result = []
    for start in range(0, 984, 12):
        ids = np.arange(start, min(start + 12, 984))
        reg = [np.load(CACHE / f"{i}.npz") for i in ids]
        im = [np.load(f"private/surface/{i}.npz") for i in ids]
        for m in MATCH:
            k = "fixed" if m == "fixedmatch" else "aligned"
            x = T.tensor(np.stack([f[k] for f in reg]), device="cuda").reshape(
                len(ids), 12, 10, 16, 128
            )
            # a deterministic global permutation stream, consistent with the training controls
            order = orders(m, 984, x.device)[ids]
            x = x.gather(2, order[..., None, None].expand_as(x))
            a, b = maps(x, m)
            if m == "randomregion":
                j = T.tensor(
                    np.random.default_rng(180 + start).random(a.shape), device=x.device
                ).argsort(-1)
                # draw one permutation per frame pair (same distribution as train-time null)
                a = a.gather(-1, j[..., :1, :].expand_as(a))
            key = "raw" if m == "fixedmatch" else "aligned"
            pix = (
                T.tensor(
                    np.stack([f[key] for f in im]), device=x.device, dtype=T.float32
                )
                .reshape(len(ids), 12, 10, 4, 7, 4, 7)
                .transpose(4, 5)
                .reshape(len(ids), 12, 10, 16, 49)
            )
            pix = F.normalize(pix - pix.mean(-1, keepdim=True), dim=-1)
            pix = pix.gather(2, order[..., None, None].expand_as(pix))
            corr = pix[:, :, :-1] @ pix[:, :, 1:].transpose(-1, -2)
            mass = a.sum(-1)
            mean = (corr * a).sum(-1) / mass.clamp_min(1e-6)
            for j, i in enumerate(ids):
                result.append(
                    dict(
                        center=groups[i],
                        method=m,
                        pixel_correlation=mean[j].mean().item(),
                        confidence=mass[j].mean().item(),
                        low_mass=(mass[j] < 0.5).float().mean().item(),
                        same_region=a[j].diagonal(dim1=-2, dim2=-1).mean().item(),
                    )
                )
        for f in reg + im:
            f.close()
    d = pd.DataFrame(result)
    d.groupby(["method", "center"]).mean().to_csv(D / "matching_quality.csv")
    wide = d.pivot_table(
        index=[d.groupby("method").cumcount(), "center"],
        columns="method",
        values="pixel_correlation",
    )
    rng = np.random.default_rng(99)
    rows = []
    for ref in MATCH:
        a = wide.neighbor - wide[ref]
        bs = []
        for c in centers:
            t = a.xs(c, level="center").values
            bs.append(rng.choice(t, (2000, len(t))).mean(1))
        lo, hi = np.quantile(np.mean(bs, 0), [0.025, 0.975])
        rows.append(
            dict(
                reference=ref,
                delta=a.groupby(level="center").mean().mean(),
                lo=lo,
                hi=hi,
            )
        )
    pd.DataFrame(rows).to_csv(D / "matching_pairs.csv", index=False)


if __name__ == "__main__":
    run()
