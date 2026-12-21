from mil import Bag, ordering, torch, nn
from study import inputs, centers, np, fit_lr, B, y, ProcessPoolExecutor
from attention import calibrate


def run(outer):
    tr, te, x, h = inputs(outer, "outer")
    seed = 17
    method = "ABMIL"
    offset = torch.tensor(fit_lr(x, tr, np.arange(len(y))), dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)
    features = torch.tensor(h.reshape(len(y), 120, 8), dtype=torch.float32)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Bag(method)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
    for epoch in range(16):
        for batch in np.array_split(rng.permutation(tr), 10):
            k = int(rng.choice(B[1:]))
            slots = (
                ordering(len(batch), int(rng.integers(1000000)))
                .transpose(0, 2, 1)
                .reshape(len(batch), 120)
            )
            bag = features[batch[:, None], slots[:, :k]]
            logits = offset[batch] + model(bag)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        embed = model.embed(features)
        w = model.attn(embed).squeeze(-1).exp().numpy()
        v = (model.out(embed).squeeze(-1) + offset[:, None]).numpy()
    target = np.load(f"private/mil_{outer}_outer.npz")
    np.testing.assert_allclose(w[te], target["weight_17"], atol=1e-5)
    np.testing.assert_allclose(v[te], target["value_17"], atol=1e-5)
    threshold, _ = calibrate(outer, "balanced")
    np.savez(
        f"preview/private_{outer}.npz",
        h=h.astype("float32"),
        w=w,
        v=v,
        t=threshold,
        offset=offset.numpy(),
    )
    torch.save(model.state_dict(), f"preview/private_{outer}.pt")
    print(outer, "verified", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, centers))
