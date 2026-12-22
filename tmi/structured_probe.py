"""Only for outer folds where adapters fail the source-only OCT gate."""

import os
from structured_screen import table, FEATURE, D
from structured_base import (
    T,
    nn,
    F,
    np,
    pd,
    centers,
    groups,
    BASE,
    REF,
    Path,
    y,
    roc_auc_score,
    Net,
    pool,
    device,
)


def probe():
    device()
    trigger = []
    for c in centers:
        scores = table(c, FEATURE, [17]).groupby("method").auc.mean()
        if (
            max(
                scores[k]
                for k in scores.index
                if k.startswith("oct_") and k != "oct_linear"
            )
            <= scores["oct_linear"]
        ):
            trigger.append(c)
    if not trigger:
        return
    prior = Path(
        os.environ.get("JEV_TOKEN_CACHE", "../../physical_1221/tmi/private/tokens")
    )
    token = []
    small = []
    for i in range(984):
        with np.load(prior / f"{i}.npz") as d:
            token.append(d["h"].astype("f").mean((1, 2)))
        with np.load(REF / f"{i}.npz") as d:
            small.append(d["x"][:, 6].astype("f").mean(1))
    proj = (
        T.randn(5120, 128, generator=T.Generator().manual_seed(326)).cuda() / 128**0.5
    )
    x = np.load(BASE / "frame_hidden.npy", mmap_mode="r")
    last = T.cat([T.tensor(v, device="cuda") @ proj for v in np.array_split(x, 32)])
    rows = []
    Y = T.tensor(y, dtype=T.float32, device="cuda")
    for c in trigger:
        for h in centers:
            if h == c:
                continue
            tr = np.flatnonzero((groups != c) & (groups != h))
            te = np.flatnonzero(groups == h)
            for layer, raw in [
                ("last", last),
                ("visual224", token),
                ("visual96", small),
            ]:
                v = (
                    raw
                    if layer == "last"
                    else T.tensor(np.stack(raw), device="cuda").view(984, 12, 10, 128)
                )
                sd, mu = T.std_mean(v[tr], dim=(0, 1, 2))
                u = ((v - mu) / sd.clamp_min(1e-5)).clamp(-6, 6)
                for kind in ["linear", "mlp"]:
                    T.manual_seed(17)
                    rng = np.random.default_rng(17)
                    net = Net(128)
                    if kind == "linear":
                        net.proj = nn.Sequential(nn.Linear(128, 256), nn.Dropout(0.25))
                    net.cuda()
                    opt = T.optim.AdamW(
                        net.parameters(), lr=0.00012, weight_decay=0.02, fused=True
                    )
                    for ep in range(20):
                        order = rng.permutation(tr)
                        for j in range(0, len(tr), 64):
                            ix = order[j : j + 64]
                            loss = F.binary_cross_entropy_with_logits(
                                pool(*net(u[ix]))[1], Y[ix]
                            )
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                    net.eval()
                    with T.no_grad():
                        auc = roc_auc_score(y[te], pool(*net(u[te]))[1].cpu().numpy())
                    rows.append(dict(outer=c, held=h, layer=layer, head=kind, auc=auc))
                    print(c, h, layer, kind, auc, flush=True)
    pd.DataFrame(rows).to_csv(D / "layer_probes.csv", index=False)


if __name__ == "__main__":
    probe()
