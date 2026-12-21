"""Run in tmi. Requires study.py and original caches. Compare calibrated minus references."""

import hashlib, time, fcntl
import argparse, os, sys, json, subprocess
from pathlib import Path

os.umask(0o077)
import numpy as np
import pandas as pd
import torch as T
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score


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


METHODS = [
    "ABMIL",
    "fullvar",
    "weighted",
    "oct_only",
    "interval",
    "random_interval",
    "single_random",
    "train_shuffle",
    "calibrated",
]
REFS = METHODS[:-1]
SETTINGS = [
    "full120",
    "reverse",
    "shuffle",
    "blocks",
    "oct_shuffle",
    "random36",
    "no4",
    "prior",
]


class Scan(Net):
    def __init__(self, d, m):
        super().__init__(d)
        self.m = m
        self.head = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.head.weight)
        gen = T.Generator().manual_seed(20261221)
        self.register_buffer("orders", T.rand(16, 10, generator=gen).argsort(-1))

    def score(self, a, v, ix=None, drop4=False):
        # ix retains original acquisition positions. Sparse tests use only observed frames.
        if ix is not None:
            a, v = a.gather(2, ix), v.gather(2, ix)
        w, z = pool(a, v)
        if self.m not in (
            "interval",
            "random_interval",
            "single_random",
            "train_shuffle",
            "calibrated",
        ):
            return z
        # Compare maximum signed deletion effects for identical window lengths.
        # Canonical sorting makes the Monte Carlo reference independent of input order.
        q = w * (v - z[:, None, None])
        tie = w.argsort(dim=-1, stable=True)
        rank = tie.gather(2, v.gather(2, tie).argsort(dim=-1, stable=True))
        order = (
            self.orders
            if v.size(-1) == 10
            else self.orders[:, : v.size(-1)].argsort(-1)
        )

        def arrange(x):
            return T.cat([x.unsqueeze(2), x.gather(2, rank)[:, :, order]], 2)

        Q, W = arrange(q), arrange(w)
        features = []
        for k in (2, 3, 4):
            if k > v.size(-1) or (drop4 and k == 4):
                features.append(T.zeros_like(w[:, :, 0]))
                continue

            def windows(t):
                return t.unfold(-1, k, 1).sum(-1)

            effect = 120 / k * windows(Q) / (1 - windows(W)).clamp_min(1e-6)
            peak = effect.amax(-1)
            real = peak[:, :, 0]
            null = peak[:, :, 1:].mean(-1)
            if self.m in ("calibrated", "train_shuffle"):
                real = real - null
            elif self.m == "single_random":
                real = peak[:, :, 1]
            elif self.m == "random_interval":
                real = null
            features.append(real)
        # Smooth maximum over sites. Retain the single-frame base pathway.
        f = T.stack(features, -1)
        return z + self.head((f.softmax(1) * f).sum(1)).squeeze(-1)


@T.no_grad()
def evaluate(model, x, b, reps):
    model.eval()
    a, v = model(x)
    n = len(x)
    gen = T.Generator(device=x.device).manual_seed(934)
    result = {k: [] for k in SETTINGS}
    if model.m == "oct_only":
        offset = T.zeros_like(b)
    else:
        offset = b

    def add(key, z):
        result[key].append((z + offset).sigmoid().cpu().numpy())

    z = model.score(a, v)
    add("full120", z)
    add("no4", model.score(a, v, drop4=True))
    add("reverse", model.score(a.flip(2), v.flip(2)))
    result["prior"].append(b.sigmoid().cpu().numpy())
    gaps = []
    for _ in range(reps):
        ix = T.rand(a.shape, device=x.device, generator=gen).argsort(-1)
        add("shuffle", model.score(a, v, ix))
        blocks = T.rand(n, 12, 5, device=x.device, generator=gen).argsort(-1)
        pair = T.stack([2 * blocks, 2 * blocks + 1], -1).flatten(2)
        add("blocks", model.score(a, v, pair))
        add("oct_shuffle", z[T.randperm(n, device=x.device, generator=gen)])
        # Reduced-budget stress test: intervals in observed rank, not physical distance.
        sparse = ix[:, :, :3].sort(-1).values
        add("random36", model.score(a, v, sparse))
        gaps.append((sparse.diff(dim=2) != 1).cpu().numpy())
    result["gap_flags"] = gaps
    return {k: np.stack(t) for k, t in result.items()}


def check(device="cpu"):
    T.set_num_threads(2)
    T.manual_seed(1)
    x = T.randn(4, 12, 10, 5120, device=device)
    for m in METHODS:
        model = Scan(5120, m).to(device).eval()
        model.head.weight.data.fill_(0.2)
        a, v = model(x)
        z = model.score(a, v)
        T.testing.assert_close(
            z, model.score(a.flip(2), v.flip(2)), atol=1e-5, rtol=1e-5
        )
        if m == "calibrated":
            assert (z - model.score(a, v, T.rand_like(a).argsort(2))).abs().max() > 1e-6
        z.sum().backward()
        assert all(
            T.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
        )
        assert all(
            np.isfinite(t).all()
            for t in evaluate(model, x, T.zeros(4, device=device), 2).values()
        )
        assert model.proj[0].weight.grad is not None
        if m in ("random_interval", "single_random"):
            tied = v.detach().round()
            T.testing.assert_close(
                model.score(a, tied),
                model.score(a.flip(2), tied.flip(2)),
                atol=1e-5,
                rtol=1e-5,
            )
    direct_check(a.detach(), v.detach())
    print(device, "checks passed", flush=True)


def direct_check(a, v):
    a, v = a[:2].double(), v[:2].double()
    w, z = pool(a, v)
    for k in (2, 3, 4):
        pairs = T.arange(12 * (11 - k), device=a.device)
        start = pairs // (11 - k) * 10 + pairs % (11 - k)
        ids = T.arange(120, device=a.device)
        deleted = (ids >= start[:, None]) & (ids < start[:, None] + k)
        expected = z[:, None] - (
            a.flatten(1)[:, None].masked_fill(deleted, -T.inf).softmax(-1)
            * v.flatten(1)[:, None]
        ).sum(-1)
        q = w * (v - z[:, None, None])
        actual = q.unfold(2, k, 1).sum(-1) / (1 - w.unfold(2, k, 1).sum(-1))
        T.testing.assert_close(actual.flatten(1), expected, atol=1e-10, rtol=1e-9)


def cached(path, te, truth, inner, reps):
    if not path.exists():
        return False
    with np.load(path) as d:
        np.testing.assert_array_equal(d["idx"], te)
        np.testing.assert_array_equal(d["y"], truth[te])
        for key in ["full120"] if inner else SETTINGS:
            p = d[key]
            assert p.shape == (
                1 if key in ["full120", "reverse", "prior", "no4"] else reps,
                len(te),
            )
            assert ((p >= 0) & (p <= 1)).all()
        if not inner:
            assert d["gap_flags"].shape == (reps, len(te), 12, 2)
            np.testing.assert_allclose(d["full120"], d["reverse"], atol=1e-5)
    return True


def fold(X, y, tr, te, b, c, out, seeds, methods, epochs, reps):
    inner = "__" in c
    truth = y.cpu().numpy()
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
            if cached(path, te, truth, inner, reps):
                continue
            started = time.monotonic()
            stream = T.Generator(device=device).manual_seed(10007 + seed)
            T.manual_seed(seed)
            rng = np.random.default_rng(seed)
            edges = T.softmax(
                -dist(u[:, :, perm] if m == "shuffled" else u, 1) / tau, dim=-1
            )
            model = Scan(x.size(-1), m).to(device)
            opt = T.optim.AdamW(
                model.parameters(), lr=0.00012, weight_decay=0.02, fused=X.is_cuda
            )
            for epoch in range(epochs):
                order = rng.permutation(tr)
                for start in range(0, len(tr), 64):
                    ids = order[start : start + 64]
                    a, v = model(x[ids])
                    if m == "train_shuffle":
                        ix = T.rand(a.shape, device=device, generator=stream).argsort(
                            -1
                        )
                        a, v = a.gather(2, ix), v.gather(2, ix)
                    w, z = pool(a, v)
                    loss = F.binary_cross_entropy_with_logits(
                        model.score(a, v) + (0 if m == "oct_only" else b[ids]), y[ids]
                    ) + penalty(
                        w,
                        v,
                        z,
                        "weighted"
                        if m == "weighted"
                        else ("ABMIL" if m == "ABMIL" else "fullvar"),
                        edges[ids],
                        perm,
                    )
                    if not T.isfinite(loss):
                        raise ValueError((c, seed, m, epoch))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.eval()
            with T.no_grad():
                a, v = model(x[te])
                direct_check(a, v)
                if inner:
                    pred = {
                        "full120": (
                            model.score(a, v) + (0 if m == "oct_only" else b[te])
                        )
                        .sigmoid()[None]
                        .cpu()
                        .numpy()
                    }
                else:
                    pred = evaluate(model, x[te], b[te], reps)
                    np.testing.assert_allclose(
                        pred["full120"], pred["reverse"], atol=1e-5
                    )
            if not all(np.isfinite(p).all() for p in pred.values()):
                raise ValueError(path)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                idx=te,
                y=truth[te],
                seconds=time.monotonic() - started,
                peak=T.cuda.max_memory_allocated(),
                **pred,
            )
            cached(tmp, te, truth, inner, reps)
            tmp.replace(path)
            print("finished", c, seed, m, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "smoke", "pilot", "full"])
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=int, default=-1)
    args = parser.parse_args()
    if args.mode == "check":
        return check()
    if args.mode == "smoke":
        return check("cuda")
    if not 1 <= args.gpus <= T.cuda.device_count():
        raise RuntimeError("Check CUDA_VISIBLE_DEVICES")
    if not os.environ.get("JEV_DATA_ROOT") or not Path("private_colpo.npy").exists():
        raise RuntimeError(
            "Set JEV_DATA_ROOT and prepare private_colpo.npy via study.py"
        )
    from study import stage, groups, centers, y, inputs, fit_lr

    out = args.out or Path("private") / ("interval_" + args.mode)
    seeds = [17] if args.mode == "pilot" else [17, 29, 43]
    methods = METHODS
    if args.worker < 0:
        out.mkdir(parents=True, exist_ok=True)
        lock = (out / "lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = dict(
            mode=args.mode,
            seeds=seeds,
            methods=methods,
            centers=list(centers),
            epochs=20,
            reps=20,
            sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            prior=hashlib.sha256(Path("private_colpo.npy").read_bytes()).hexdigest(),
        )
        config = out / "config.json"
        if config.exists():
            assert json.loads(config.read_text()) == cfg
        else:
            assert not list(out.glob("*.npz"))
            config.write_text(json.dumps(cfg))
        (out / "script.txt").write_text(Path(__file__).read_text())
        for c in centers:
            for held in ["outer", *[h for h in centers if h != c]]:
                if not (
                    stage(200) / "private/fold_features" / c / (held + ".joblib")
                ).exists():
                    print("MISSING", c, held, flush=True)
                    if held == "outer":
                        raise FileNotFoundError(c)
        workers = [
            subprocess.Popen([sys.executable, *sys.argv, "--worker", str(i)])
            for i in range(args.gpus)
        ]
        codes = [w.wait() for w in workers]
        if any(codes):
            raise RuntimeError(codes)
        for c in centers:
            for seed in seeds:
                for m in methods:
                    assert cached(
                        out / f"private_{c}_{seed}_{m}.npz",
                        np.flatnonzero(groups == c),
                        y,
                        False,
                        20,
                    )
        from interval_report import report

        report(out, centers, seeds, methods)
        print("Reports saved under", out)
        return
    jobs = [
        (c, h)
        for c in centers
        for h in ["outer", *[v for v in centers if v != c]]
        if (stage(200) / "private/fold_features" / c / (h + ".joblib")).exists()
    ]

    def tag(c, h):
        return c if h == "outer" else c + "__" + h

    def complete():
        return all((out / (tag(*j) + ".ok")).exists() for j in jobs)

    while not complete():
        used = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(args.worker),
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ]
            )
        )
        if used < 200:
            break
        time.sleep(10)
    if complete():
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
    for c, h in jobs[:: 1 if args.worker == 0 else -1]:
        key = tag(c, h)
        with (out / (key + ".lock")).open("w") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            tr, te, x, _ = inputs(c, h)
            np.testing.assert_array_equal(
                te, np.flatnonzero(groups == (c if h == "outer" else h))
            )
            if all(
                cached(out / f"private_{key}_{seed}_{m}.npz", te, y, h != "outer", 20)
                for seed in seeds
                for m in methods
            ):
                (out / (key + ".ok")).touch()
                continue
            b = T.tensor(
                fit_lr(x, tr, np.arange(len(y))), device="cuda", dtype=T.float32
            )
            fold(X, Y, tr, te, b, key, out, seeds, methods, 20, 20)
            (out / (key + ".ok")).touch()


if __name__ == "__main__":
    main()
