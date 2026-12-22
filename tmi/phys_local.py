"""Frozen OCT grid, soft regional support and order controls."""

import sys
import time

from torch import nn

from phys_global import BASE, F, T, penalty
from study import Path, centers, fit_lr, inputs, np, y

L = Path("private/local")
L.mkdir(exist_ok=True)
CACHE = Path("private/region")
MATCH = [
    "identity",
    "neighbor",
    "randomscan",
    "randomregion",
    "reverse",
    "vision",
    "position",
    "depth",
    "fixedmatch",
]
LOCAL = ["global128", "tokenmean", "attention", "fixed", "aligned"] + MATCH


def region():
    CACHE.mkdir(exist_ok=True)
    while True:
        names = [
            p.name
            for p in Path("private/tokens").glob("[0-9]*.npz")
            if p.stem.isdigit()
            and not (CACHE / p.name).exists()
            and (Path("private/surface") / p.name).exists()
        ]
        for name in names:
            s = np.load("private/surface/" + name)
            a = T.tensor(np.load("private/tokens/" + name)["h"]).float()
            offsets = T.tensor(s["s"]).reshape(120, 4, 4).float().mean(2) - 48
            offsets[s["failed"]] = 0

            def pool16(shift):
                y, x = T.meshgrid(T.arange(4), T.arange(4), indexing="ij")
                yy = (y[None] + 0.5) * 56 + shift[:, None]
                xx = (x[None] + 0.5) * 56 + T.zeros_like(yy)
                xy = T.stack([xx, yy], -1) / 112 - 1
                return (
                    F.grid_sample(
                        a.permute(0, 3, 1, 2),
                        xy,
                        align_corners=False,
                        padding_mode="border",
                    )
                    .flatten(2)
                    .transpose(1, 2)
                    .half()
                    .numpy()
                )

            tmp = CACHE / "temp.npz"
            np.savez(
                tmp,
                tokenmean=a.mean((1, 2)).half().numpy(),
                fixed=pool16(offsets * 0),
                aligned=pool16(offsets),
            )
            tmp.replace(CACHE / name)
        if len(list(CACHE.glob("[0-9]*.npz"))) == 984:
            return
        time.sleep(5)


def maps(x, kind):
    # x is B,12,10,16,128. Compare adjacent pairs bidirectionally.
    y, g = T.meshgrid(
        T.arange(4, device=x.device), T.arange(4, device=x.device), indexing="ij"
    )
    dx, dy = [(u.reshape(-1, 1) - u.flatten()).float().square() for u in [g, y]]
    a = F.normalize(x.float() - x.float().mean(-2, keepdim=True), dim=-1)
    d = (1 - a[:, :, :-1] @ a[:, :, 1:].transpose(-1, -2)).clamp_min(0)
    if kind == "position":
        cost = (dx + dy).expand_as(d)
    elif kind == "vision":
        cost = 4 * d
    elif kind == "depth":
        cost = 4 * d + dy
    elif kind == "identity":
        cost = 100 * (dx + dy) + 4 * d
    else:
        cost = 4 * d + dx + dy

    def weights(cost):
        # an extra unmatched state, cost 2, has no value contribution
        return F.pad(-cost, (0, 1), value=-2.0).softmax(-1)[..., :16]

    return weights(cost), weights(cost.transpose(-1, -2))


def orders(kind, n, device):
    gen = T.Generator(device=device).manual_seed(331)
    if kind == "randomscan":
        return T.rand(n, 12, 10, device=device, generator=gen).argsort(2)
    if kind == "reverse":
        return T.arange(9, -1, -1, device=device).expand(n, 12, -1)
    return T.arange(10, device=device).expand(n, 12, -1)


def match(raw, kind):
    n = len(raw)
    ix = orders(kind, n, raw.device)
    x = raw.gather(2, ix[..., None, None].expand_as(raw))
    parts = [[], []]
    gen = T.Generator(device=x.device).manual_seed(998)
    for batch in x.split(32):
        for i, W in enumerate(maps(batch, kind)):
            if kind == "randomregion":
                j = T.rand(
                    *W.shape[:-2], 1, 16, device=x.device, generator=gen
                ).argsort(-1)
                W = W.gather(-1, j.expand_as(W))
            parts[i].append(W.half())
    return x, tuple(T.cat(a) for a in parts)


def support(v, M):
    a, b = [w.float() for w in M]

    def add(p, q):
        return F.pad(p, (0, 0, 0, 1)) + F.pad(q, (0, 0, 1, 0))

    count = add(T.ones_like(v[:, :, :-1]), T.ones_like(v[:, :, 1:]))
    mass = add(a.sum(-1), b.sum(-1))
    s = add(
        (a @ v[:, :, 1:, :, None]).squeeze(-1), (b @ v[:, :, :-1, :, None]).squeeze(-1)
    ) / mass.clamp_min(1e-6)
    return s, mass / count


class Region(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(128, 2)
        self.pos = nn.Parameter(T.zeros(16))
        self.coeff = nn.Parameter(T.zeros(2))

    def forward(self, x, M, m):
        a, v = self.proj(x).unbind(-1)
        s, conf = support(v, M) if M else (v, T.zeros_like(v))
        change = abs(s - v)
        v1 = v + conf * (self.coeff[0] * s + self.coeff[1] * change)
        score = a if x.size(-2) == 1 or m == "attention" else a + self.pos
        mass = score.flatten(1).softmax(1).view_as(score)
        w = mass.sum(-1)
        frame = (mass * v1).sum(-1) / w.clamp_min(1e-9)
        z = (mass * v1).sum((1, 2, 3))
        return z, penalty(w, frame, z, "fullvar", None, None), (v, s, change, conf)


def local_data(m):
    if m == "global128":
        proj = (
            T.randn(5120, 128, generator=T.Generator().manual_seed(326)).cuda()
            / 128**0.5
        )
        x = np.load(BASE / "frame_hidden.npy", mmap_mode="r")
        return T.cat(
            [(T.tensor(b, device="cuda") @ proj).half() for b in np.array_split(x, 32)]
        ).unsqueeze(-2), None
    key = (
        "fixed"
        if m in ["attention", "fixed", "fixedmatch"]
        else ("tokenmean" if m == "tokenmean" else "aligned")
    )
    x = T.tensor(
        np.stack([np.load(CACHE / f"{i}.npz")[key] for i in range(984)]), device="cuda"
    ).reshape(984, 12, 10, -1, 128)
    return match(x, m) if m in MATCH else (x, None)


def run_local(m):
    T.backends.cuda.matmul.allow_tf32 = True
    raw, M = local_data(m)
    Y = T.tensor(y, device="cuda").float()
    for c in centers:
        for h in ["outer", *[v for v in centers if v != c]]:
            tr, te, cov, _ = inputs(c, h)
            b = T.tensor(fit_lr(cov, tr, np.arange(len(y))), device="cuda").float()
            # use only source observations for normalization
            sd, mu = T.std_mean(raw[tr].float(), (0, 1, 2, 3))
            x = T.cat(
                [
                    ((part.float() - mu) / sd.clamp_min(0.0001)).clamp(-6, 6)
                    for part in raw.split(64)
                ]
            )
            for seed in [17, 29, 43]:
                path = L / f"{c}_{h}_{seed}_{m}.npz"
                if path.exists():
                    with np.load(path) as prior:
                        assert (
                            np.array_equal(prior["ids"], te)
                            and np.isfinite(prior["z"]).all()
                        )
                    continue
                T.manual_seed(seed)
                rng = np.random.default_rng(seed)
                net = Region().cuda()
                opt = T.optim.AdamW(
                    net.parameters(), lr=0.00012, weight_decay=0.02, fused=True
                )
                start = time.monotonic()

                def forward(ids, features):
                    return net(
                        features[ids], tuple(w[ids] for w in M) if M else None, m
                    )

                for ep in range(20):
                    order = rng.permutation(tr)
                    for j in range(0, len(tr), 64):
                        ids = order[j : j + 64]
                        z, reg, _ = forward(ids, x)
                        loss = (
                            F.binary_cross_entropy_with_logits(z + b[ids], Y[ids]) + reg
                        )
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                with T.no_grad():
                    z, reg, signals = forward(te, x)
                    data = dict(
                        ids=te,
                        z=(z + b[te]).cpu().numpy(),
                        prior=b[te].cpu().numpy(),
                        coeff=net.coeff.cpu().numpy(),
                        seconds=time.monotonic() - start,
                    )
                    assert np.isfinite(data["z"]).all()
                    if m == "neighbor" and h == "outer" and seed == 17:
                        data["regions"] = T.stack(signals, -1).half().cpu().numpy()
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, **data)
                tmp.replace(path)
                print(c, h, m, seed, round(data["seconds"], 2), flush=True)
            del x


if __name__ == "__main__":
    if sys.argv[1] == "pool":
        region()
    else:
        for m in sys.argv[1:]:
            run_local(m)
