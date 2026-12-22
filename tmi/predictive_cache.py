import sys, os, time
import torch as t
from study import inputs, fit_lr, centers, y, groups, stage, Path, np, json, keys
from jev_interval import Net, pool, F
from phys_global import BASE

root = Path("private/data")
root.mkdir(exist_ok=True)


def prepare(worker):
    t.backends.cuda.matmul.allow_tf32 = True
    X = t.tensor(np.load(BASE / "frame_hidden.npy"), device="cuda")
    assert X.shape == (984, 12, 10, 5120) and t.isfinite(X).all()
    proj = t.randn(5120, 256, generator=t.Generator().manual_seed(326)).cuda() / 16
    for j, (c, h) in enumerate(
        (c, h) for c in centers for h in [*[v for v in centers if v != c], "outer"]
    ):
        if j % 2 != worker:
            continue
        dest = root / f"{c}_{h}.npz"
        if dest.exists():
            continue
        tr, te, cov, _ = inputs(c, h)
        prior = fit_lr(cov, tr, np.arange(len(y)))
        sd, mu = t.std_mean(X[tr], dim=(0, 1, 2))
        x = ((X - mu) / sd.clamp_min(1e-5)).clamp(-6, 6)
        v = x @ proj
        dev, avg = t.std_mean(v[tr], dim=(0, 1, 2))
        v = ((v - avg) / dev.clamp_min(0.0001)).clamp(-6, 6)
        Y = t.tensor(y, device="cuda", dtype=t.float32)
        scores = []
        for seed in (17, 29, 43):
            t.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = Net(5120).cuda()
            opt = t.optim.AdamW(
                net.parameters(), lr=0.00012, weight_decay=0.02, fused=True
            )
            for epoch in range(20):
                order = rng.permutation(tr)
                for k in range(0, len(order), 64):
                    ix = order[k : k + 64]
                    z = pool(*net(x[ix]))[1]
                    loss = F.binary_cross_entropy_with_logits(z, Y[ix])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            net.eval()
            with t.no_grad():
                scores.append(pool(*net(x[te]))[1].cpu().numpy())
        assert np.isfinite(scores).all()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, tr=tr, te=te, b=prior, oct=scores, x=v.half().cpu().numpy())
        tmp.replace(dest)
        print(c, h, time.ctime(), flush=True)


if __name__ == "__main__":
    prepare(int(sys.argv[1]))
