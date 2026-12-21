"""Masked latent forecasting with finite-population residual training on JEV targets."""

from study import np, groups, centers, y, Path, ProcessPoolExecutor
from mil import Bag, torch, nn
from preview_pixels import sites
import sys

out = Path("preview")
N = len(y)
sizes = np.load(out / "private_meta.npz")["sizes"]
torch.set_num_threads(1)


def center(x):
    return x - x.mean(1, keepdim=True)


class Predictor(nn.Module):
    def __init__(self, dim, pixel):
        super().__init__()
        self.pixel = pixel
        if pixel:
            self.preview = nn.Sequential(
                nn.Conv2d(1, 6, 5, 2, 2),
                nn.GELU(),
                nn.AvgPool2d(2),
                nn.Conv2d(6, 8, 3, 2, 1),
                nn.GELU(),
                nn.Flatten(),
                nn.Linear(144, 16),
            )
        self.context = nn.Sequential(
            nn.Linear(dim + (16 if pixel else 0), 48), nn.GELU(), nn.Linear(48, 32)
        )
        self.sequence = nn.Conv1d(32, 32, 3, padding=1)
        self.decoder = nn.Sequential(nn.GELU(), nn.Linear(32, 8))

    def forward(self, x, preview):
        if self.pixel:
            feat = self.preview(preview.flatten(0, 1)).reshape(len(x), 10, 16)
            x = torch.cat([x, feat], -1)
        v = self.context(x)
        return self.decoder(v + self.sequence(v.transpose(1, 2)).transpose(1, 2))


def evidence(teacher, h, base, t):
    embed = teacher.embed(h)
    weight = teacher.attn(embed).squeeze(-1).exp()
    value = teacher.out(embed).squeeze(-1) + base[:, None]
    return torch.stack([weight * (value - t), weight], -1)


def train(teacher, base, t, x, images, h, truth, tr, te, loss_mode, seed, hidden):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Predictor(x.shape[-1], images is not None)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scale = center(truth[tr][:, hidden]).square().mean((0, 1)).clamp_min(1e-7)

    def forward(ix):
        pred = model(x[ix], None if images is None else images[ix])
        return pred, evidence(teacher, pred, base[ix], t)

    for epoch in range(22 if images is not None else 14):
        model.train()
        for ix in np.array_split(rng.permutation(tr), max(1, len(tr) // 96)):
            pred, ev = forward(ix)
            error = pred[:, hidden] - h[ix][:, hidden]
            loss = error.square().mean()
            if loss_mode == "residual":
                residual = center((ev - truth[ix])[:, hidden])
                loss = loss + 0.35 * (residual.square() / scale).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pairs = [forward(part) for part in np.array_split(te, max(1, len(te) // 128))]
        return tuple(torch.cat([item[i] for item in pairs]).numpy() for i in range(2))


def run(job):
    c, phase, seed = job
    d = np.load(out / f"private_{c}.npz")
    teacher = Bag("ABMIL")
    teacher.load_state_dict(torch.load(out / f"private_{c}.pt", weights_only=True))
    teacher.requires_grad_(False)
    t = float(d["t"])
    all_h = d["h"]
    pilot = [0, 9] if phase != "prefix" else [0, 1]
    hidden = np.setdiff1d(np.arange(10), pilot)
    all_p = all_h[:, :, pilot].reshape(N, 12, 16)
    near = (np.roll(all_p, 1, 1) + np.roll(all_p, -1, 1)) / 2
    far = np.roll(all_p, 6, 1)
    full = phase == "meta"
    patients = np.repeat(np.arange(N), 12) if full else np.arange(N)
    loc = np.tile(np.arange(12), N) if full else sites
    tr = np.flatnonzero(groups[patients] != c)
    te = np.flatnonzero(groups[patients] == c)
    h = torch.tensor(all_h[patients, loc])
    base = torch.tensor(d["offset"][patients])
    truth = evidence(teacher, h, base, t)
    w = d["w"].reshape(N, 12, 10)[patients, loc]
    v = d["v"].reshape(N, 12, 10)[patients, loc]
    np.testing.assert_allclose(truth[:, :, 0], w * (v - t), atol=1e-5)
    length = np.log(sizes[patients, loc].astype(float))
    length = (length - length.mean(1, keepdims=True)) / length.std(
        1, keepdims=True
    ).clip(0.002)
    pixel = None
    if not full:
        archive = np.load(out / "private_pixels.npz")
        np.testing.assert_array_equal(archive["sites"], loc)
        pixel = (
            torch.tensor(archive["pixels"][:, :, None], dtype=torch.float32) / 64 - 1.5
        )
    designs = (
        ["order", "size", "adjacent", "opposite"]
        if full
        else [
            "order",
            "size",
            "pixel_latent",
            "pixel",
            "pixel_shuffle",
            "pixel_adjacent",
        ]
    )
    records = {}
    idx = np.arange(len(loc))
    for name in designs:
        aux = length if name == "size" else np.zeros_like(length)
        extra = np.zeros_like(all_p[patients, loc])
        if name in ["adjacent", "pixel_adjacent"]:
            extra = near[patients, loc]
        if name == "opposite":
            extra = far[patients, loc]
        context = np.column_stack([all_p[patients, loc], extra, np.eye(12)[loc]])
        x = np.concatenate(
            [
                np.repeat(context[:, None], 10, axis=1),
                np.broadcast_to(np.eye(10), (len(loc), 10, 10)),
                aux[..., None],
            ],
            axis=2,
        )
        images = pixel if name.startswith("pixel") else None
        if name == "pixel_shuffle":
            order = np.random.default_rng(seed).random((N, 10)).argsort(1)
            images = pixel[idx[:, None], order]
        ph, pe = train(
            teacher,
            base,
            t,
            torch.tensor(x, dtype=torch.float32),
            images,
            h,
            truth,
            tr,
            te,
            "latent" if name == "pixel_latent" else "residual",
            seed,
            hidden,
        )
        records[name] = pe[:, hidden]
        records[name + "_latent_mse"] = (
            (ph[:, hidden] - h[te][:, hidden].numpy()) ** 2
        ).mean((1, 2))
    records["truth"] = truth[te].numpy()
    records["hidden"] = hidden
    records["patient"] = patients[te]
    records["loc"] = loc[te]
    records["t"] = t
    records["constant_latent_mse"] = (
        ((h[te][:, hidden] - h[te][:, pilot].mean(1, keepdim=True)) ** 2)
        .mean((1, 2))
        .numpy()
    )
    np.savez_compressed(out / f"private_{phase}_{seed}_{c}.npz", **records)
    print(c, phase, seed, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as pool:
        list(
            pool.map(
                run,
                [
                    (c, phase, s)
                    for phase in sys.argv[1:]
                    for s in [17, 29, 43]
                    for c in centers
                ],
            )
        )
