"""Endpoint-conditioned latent predictor constrained to the observed feature chord."""

from predictive_jev import (
    torch,
    nn,
    np,
    centers,
    groups,
    sites,
    N,
    out,
    Bag,
    evidence,
    ProcessPoolExecutor,
)
from metrics import bootstrap
import pandas as pd


def run(job):
    c, phase, seed = job
    torch.manual_seed(seed)
    pilot = [0, 9] if phase == "pixel" else [0, 1]
    hidden = np.setdiff1d(np.arange(10), pilot)
    d = np.load(out / f"private_{c}.npz")
    h = torch.tensor(d["h"][np.arange(N), sites])
    head = Bag("ABMIL")
    head.load_state_dict(torch.load(out / f"private_{c}.pt", weights_only=True))
    head.requires_grad_(False)
    b = torch.tensor(d["offset"])

    def predict(z):
        return evidence(head, z, b, float(d["t"]))

    label = predict(h[:, hidden])
    tr = groups != c
    scale = label[tr].var(1).mean(0).clamp_min(1e-7)
    te = ~tr
    x = (
        torch.tensor(
            np.load(out / "private_pixels.npz")["pixels"], dtype=torch.float32
        ).flatten(2)
        / 255
    )
    aux = []
    for j in pilot:
        dist = (x[:, hidden] - x[:, j : j + 1]).square().mean(-1).sqrt()
        aux.append(dist / dist.mean(1, keepdim=True).clamp_min(1e-6) - 1)
    aux = torch.stack(aux, -1)
    position = torch.eye(8).expand(N, -1, -1)
    mid = h[:, pilot].mean(1, keepdim=True)
    diff = h[:, pilot[1] : pilot[1] + 1] - h[:, pilot[0] : pilot[0] + 1]
    result = {"base": label[te, :, 0].var(1).numpy()}
    for name in [
        "order",
        "preview",
        "latent",
        "shifted",
        "latent_order",
        "latent_shifted",
    ]:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(10, 12), nn.Tanh(), nn.Linear(12, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.015)
        a = aux if not name.endswith("shifted") else aux.roll(4, 1)
        features = torch.cat(
            [position, torch.zeros_like(aux) if name.endswith("order") else a], 2
        )
        for epoch in range(61):
            pred = mid + net(features) * diff
            err = predict(pred) - label
            if epoch == 60:
                break
            loss = (pred[tr] - h[tr][:, hidden]).square().mean()
            if not name.startswith("latent"):
                loss = loss + (err[tr].var(1) / scale).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        result[name] = err[te, :, 0].var(1).detach().numpy()
    return c, phase, seed, result


if __name__ == "__main__":
    rows = []
    weights = bootstrap()
    storage = {}
    with ProcessPoolExecutor(8) as pool:
        for c, phase, seed, values in pool.map(
            run,
            [
                (c, p, s)
                for p in ["pixel", "prefix"]
                for s in [17, 29, 43]
                for c in centers
            ],
        ):
            for key, v in values.items():
                storage.setdefault((phase, key), np.zeros(N))[groups == c] += v / 3
    for (phase, key), v in storage.items():
        base = storage[phase, "base"]
        for ref in [
            "base",
            "order",
            "latent",
            "shifted",
            "latent_order",
            "latent_shifted",
        ]:
            delta = storage[phase, ref] - v
            lo, hi = np.quantile((weights @ delta) / (weights @ base), [0.025, 0.975])
            rows.append(
                dict(
                    phase=phase,
                    method=key,
                    ref=ref,
                    improvement=delta.sum() / base.sum(),
                    lo=lo,
                    hi=hi,
                )
            )
    pd.DataFrame(rows).to_csv(out / "gate.csv", index=False)
