"""Run from tmi: python spatial.py check | pilot | full [--gpus 2].
Requires the original private archive and private_colpo.npy (study.py).
Outputs contain private predictions. Use a fresh output directory per run.
"""

import argparse, os, sys, json, subprocess
from pathlib import Path

os.umask(0o077)
import numpy as np
import pandas as pd
import torch as T
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

METHODS = [
    "ABMIL",
    "variance",
    "fullvar",
    "swap",
    "adjvar",
    "adjswap",
    "weightedvar",
    "weighted",
    "shuffled",
]
REFS = [m for m in METHODS if m != "weighted"]


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25)
        )
        self.att = nn.Sequential(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1))
        self.value = nn.Linear(256, 1)

    def forward(self, x):
        h = self.proj(x)
        return self.att(h).squeeze(-1), self.value(h).squeeze(-1)


def pool(a, v):
    w = a.flatten(1).softmax(1).reshape_as(a)
    return w, (w * v).sum((1, 2))


def penalty(w, v, z, m, edges, perm):
    if m == "ABMIL":
        return z.sum() * 0
    if m == "variance":
        z = z.detach()
    q = 120 * w * (v - z[:, None, None])
    if m in ["variance", "fullvar"]:
        return 0.1 * q.var(-1, unbiased=False).mean()
    if m == "swap":
        return (
            0.05
            * (
                (q.unsqueeze(-1) - q.unsqueeze(-2))
                / (1 + w.unsqueeze(-1) - w.unsqueeze(-2)).clamp_min(1e-6)
            )
            .square()
            .mean()
        )
    if m == "shuffled":
        q = q[:, :, perm]
        w = w[:, :, perm]
    dq = q.diff(dim=2)
    dw = w.diff(dim=2)
    cost = dq.square()
    if m not in ["adjvar", "weightedvar"]:
        cost = (
            cost
            * 0.5
            * (
                (1 + dw).clamp_min(1e-6).reciprocal().square()
                + (1 - dw).clamp_min(1e-6).reciprocal().square()
            )
        )
    if m in ["adjvar", "adjswap"]:
        return 0.05 * cost.mean()
    return 0.05 * ((edges * cost).sum(2) / edges.sum(2).clamp_min(1e-9)).mean()


def intervals(w, v, z):
    # Signed full minus deleted logit. Order by length, then start.
    def prefix(x):
        return F.pad(x.cumsum(2), (1, 0))

    mass = prefix(w)
    contrib = prefix(w * (v - z[:, None, None]))
    return T.cat(
        [
            (contrib[:, :, k:] - contrib[:, :, :-k])
            / (1 - (mass[:, :, k:] - mass[:, :, :-k])).clamp_min(1e-9)
            for k in range(1, 11)
        ],
        2,
    )


def draws(n, device, reps):
    gen = T.Generator(device=device).manual_seed(934)
    for k in [3, 4, 6]:
        j = T.arange(k, device=device)
        yield "uniform", k, j.new_tensor(
            np.linspace(0, 9, k).round().astype(int)
        ).expand(1, n, 12, k)
        shape = (reps, n, 12)
        yield "random", k, T.rand((*shape, 10), generator=gen, device=device).argsort(
            -1
        )[..., :k]
        yield "block", k, T.randint(
            11 - k, (*shape, 1), generator=gen, device=device
        ) + j
        start = T.randint(k + 1, (*shape, 1), generator=gen, device=device)
        yield "gap", k, j + (j >= start) * (10 - k)


@T.no_grad()
def predict(model, x, b, reps):
    model.eval()
    a, v = model(x)
    w, z = pool(a, v)
    result = {"full120": (z + b).sigmoid()[None].cpu().numpy()}
    for mode, k, ix in draws(len(x), x.device, reps):

        def select(t):
            return t.unsqueeze(0).expand(len(ix), -1, -1, -1).gather(3, ix).flatten(2)

        result[mode + str(k * 12)] = (
            ((select(a).softmax(-1) * select(v)).sum(-1) + b).sigmoid().cpu().numpy()
        )
    return result, intervals(w, v, z).cpu().numpy()


def fold(X, y, tr, te, b, c, out, seeds, methods, epochs, reps):
    device = X.device
    sd, mu = T.std_mean(X[tr], (0, 1, 2))
    x = ((X - mu) / sd.clamp_min(1e-5)).clamp(-6, 6)
    # Cosine distance is only a frozen-feature proxy for structural differences.
    u = F.normalize(x, dim=-1)

    def dist(t, k):
        return (1 - (t[:, :, k:] * t[:, :, :-k]).sum(-1)).clamp_min(0)

    tau = dist(u, 1)[tr].median().clamp_min(1e-6)
    stats = []
    for k in range(1, 10):
        d = dist(u, k).mean((1, 2))
        for label in [0, 1]:
            stats.append(
                dict(
                    center=c,
                    lag=k,
                    label=label,
                    train_distance=d[tr][y[tr] == label].mean().item(),
                    tau=tau.item(),
                )
            )
    pd.DataFrame(stats).to_csv(out / f"lag_{c}.csv", index=False)
    for seed in seeds:
        perm = T.randperm(10, generator=T.Generator().manual_seed(seed + 100)).to(
            device
        )
        for m in methods:
            path = out / f"private_{c}_{seed}_{m}.npz"
            T.manual_seed(seed)
            rng = np.random.default_rng(seed)
            edges = T.softmax(
                -dist(u[:, :, perm] if m == "shuffled" else u, 1) / tau, dim=-1
            )
            model = Net(x.size(-1)).to(device)
            opt = T.optim.AdamW(
                model.parameters(), lr=0.00012, weight_decay=0.02, fused=X.is_cuda
            )
            for epoch in range(epochs):
                order = rng.permutation(tr)
                for start in range(0, len(tr), 64):
                    ids = order[start : start + 64]
                    a, v = model(x[ids])
                    w, z = pool(a, v)
                    loss = F.binary_cross_entropy_with_logits(
                        z + b[ids], y[ids]
                    ) + penalty(w, v, z, m, edges[ids], perm)
                    if not T.isfinite(loss):
                        raise ValueError((c, seed, m, epoch))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            pred, delta = predict(model, x[te], b[te], reps)
            if not all(np.isfinite(t).all() for t in [delta, *pred.values()]):
                raise ValueError(path)
            np.savez_compressed(
                path, idx=te, y=y[te].cpu().numpy(), delta=delta, **pred
            )
            print("finished", c, seed, m, flush=True)


def report(out, centers, seeds, methods, B=2000):
    rows = []
    paired = {}
    rng = np.random.default_rng(543)
    for c in centers:
        with np.load(out / f"private_{c}_{seeds[0]}_ABMIL.npz") as f:
            Y = f["y"].astype(int)
            idx = f["idx"]
        n = Y.sum()
        r = len(Y) - n
        if min(n, r) == 0:
            raise ValueError("single class center")
        U = rng.multinomial(n, np.ones(n) / n, B) / n
        V = rng.multinomial(r, np.ones(r) / r, B) / r
        for m in methods:
            pooled = {}
            for seed in seeds:
                with np.load(out / f"private_{c}_{seed}_{m}.npz") as f:
                    np.testing.assert_array_equal(f["idx"], idx)
                    np.testing.assert_array_equal(f["y"], Y)
                    full = f["full120"]
                    for name in f.files:
                        if name in ["idx", "y", "delta"]:
                            continue
                        p = f[name]
                        cls = p >= 0.5
                        rows.append(
                            dict(
                                center=c,
                                seed=seed,
                                method=m,
                                setting=name,
                                auc=np.mean([roc_auc_score(Y, t) for t in p]),
                                ap=np.mean([average_precision_score(Y, t) for t in p]),
                                brier=((p - Y) ** 2).mean(),
                                sens=cls[:, Y == 1].mean(),
                                spec=1 - cls[:, Y == 0].mean(),
                                mae=abs(p - full).mean(),
                                flip=(cls != (full >= 0.5)).mean(),
                            )
                        )
                        if name in [
                            "full120",
                            "uniform36",
                            "random36",
                            "gap36",
                            "block36",
                        ]:
                            d = p[:, Y == 1, None] - p[:, None, Y == 0]
                            pooled[name] = pooled.get(name, 0) + (
                                (d > 0) + 0.5 * (d == 0)
                            ).mean(0) / len(seeds)
            for name, M in pooled.items():
                paired[c, m, name] = ((U @ M) * V).sum(1)
    df = pd.DataFrame(rows)
    df.to_csv(out / "detail.csv", index=False)
    summary = df.drop(columns=["seed", "center"]).groupby(["method", "setting"]).mean()
    summary.to_csv(out / "summary.csv")
    comparisons = []
    for name in pooled:
        for ref in REFS:
            if ref not in methods:
                continue
            diff = np.mean(
                [paired[c, "weighted", name] - paired[c, ref, name] for c in centers], 0
            )
            comparisons.append(
                dict(
                    setting=name,
                    ref=ref,
                    delta=summary.loc[("weighted", name), "auc"]
                    - summary.loc[(ref, name), "auc"],
                    lo=np.quantile(diff, 0.025),
                    hi=np.quantile(diff, 0.975),
                )
            )
    pd.DataFrame(comparisons).to_csv(out / "paired.csv", index=False)


def check():
    import tempfile

    T.set_num_threads(1)
    T.manual_seed(17)
    a, v = T.randn(2, 12, 10, dtype=T.float64)
    w, z = pool(a[None], v[None])
    D = intervals(w, v[None], z)[0]
    ix = T.arange(120)
    for s in range(12):
        col = 0
        for k in range(1, 11):
            for j in range(11 - k):
                start = s * 10 + j
                keep = (ix < start) | (ix >= start + k)
                new = a.flatten()[keep].softmax(0) @ v.flatten()[keep]
                T.testing.assert_close(D[s, col], z[0] - new, atol=1e-11, rtol=0)
                col += 1
    errors = []
    for j in range(120):
        for i in [j - 1, j + 1]:
            if i // 10 != j // 10:
                continue
            x = ix.clone()
            x[j] = i
            errors.append(a.flatten()[x].softmax(0) @ v.flatten()[x] - z[0])
    expected = 0.05 * (120 * T.stack(errors)).square().mean()
    T.testing.assert_close(
        penalty(w, v[None], z, "adjswap", None, None), expected, atol=1e-10, rtol=0
    )
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        fold(
            T.randn(24, 12, 10, 24),
            T.arange(24).float() % 2,
            np.arange(16),
            np.arange(16, 24),
            T.zeros(24),
            "demo",
            out,
            [17],
            METHODS,
            1,
            2,
        )
        report(out, ["demo"], [17], METHODS, 20)
        assert len(pd.read_csv(out / "summary.csv")) == 13 * len(METHODS)
        assert len(pd.read_csv(out / "paired.csv")) == 5 * len(REFS)
    print("PASS: 660 intervals, 216 directed neighbors, synthetic training and reports")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "pilot", "full"])
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=int, default=-1)
    args = parser.parse_args()
    if args.mode == "check":
        return check()
    if not 1 <= args.gpus <= T.cuda.device_count():
        raise RuntimeError("Check CUDA_VISIBLE_DEVICES")
    if not os.environ.get("JEV_DATA_ROOT") or not Path("private_colpo.npy").exists():
        raise RuntimeError(
            "Set JEV_DATA_ROOT and prepare private_colpo.npy via study.py"
        )
    from study import stage, groups, centers, y, inputs, fit_lr

    out = args.out or Path("private") / ("spatial_" + args.mode)
    seeds = [17] if args.mode == "pilot" else [17, 29, 43]
    methods = (
        ["ABMIL", "swap", "adjswap", "weighted", "shuffled"]
        if args.mode == "pilot"
        else METHODS
    )
    if args.worker < 0:
        out.mkdir(parents=True, exist_ok=False)
        (out / "script.txt").write_text(Path(__file__).read_text())
        workers = [
            subprocess.Popen([sys.executable, *sys.argv, "--worker", str(i)])
            for i in range(args.gpus)
        ]
        codes = [w.wait() for w in workers]
        if any(codes):
            raise RuntimeError(codes)
        report(out, centers, seeds, methods)
        print("Reports saved under", out)
        return
    T.cuda.set_device(args.worker)
    T.backends.cuda.matmul.allow_tf32 = True
    base = stage(196).parent / "197_rime_jev_20261012/private"
    index = json.loads((base / "PACKED_FRAME_INDEX.json").read_text())
    if len(index) != 984 * 120 or any(
        (a["patient"], a["site"], a["frame"]) != (j // 120, j // 10 % 12, j % 10)
        for j, a in enumerate(index)
    ):
        raise ValueError("Invalid scan order")
    X = T.from_numpy(np.load(base / "frame_hidden.npy")).to("cuda", dtype=T.float32)
    if X.shape != (984, 12, 10, 5120) or not X.isfinite().all():
        raise ValueError("Invalid frame cache")
    Y = T.tensor(y, device="cuda", dtype=T.float32)
    for c in centers[args.worker :: args.gpus]:
        tr, te, x, _ = inputs(c, "outer")
        np.testing.assert_array_equal(te, np.where(groups == c)[0])
        b = T.tensor(fit_lr(x, tr, np.arange(len(y))), device="cuda", dtype=T.float32)
        fold(X, Y, tr, te, b, c, out, seeds, methods, 20, 20)


if __name__ == "__main__":
    main()
