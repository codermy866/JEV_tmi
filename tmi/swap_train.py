from study import *
import torch as T, sys, time
from torch import nn

gpu = int(sys.argv[1])
T.cuda.set_device(gpu)
print(T.__version__, T.cuda.get_device_name(), flush=True)
T.backends.cuda.matmul.allow_tf32 = True
base = stage(196).parent / "197_rime_jev_20261012/private"
assert all(
    (a["patient"], a["site"], a["frame"]) == (j // 120, j // 10 % 12, j % 10)
    for j, a in enumerate(json.loads((base / "PACKED_FRAME_INDEX.json").read_text()))
)
X = T.from_numpy(np.load(base / "frame_hidden.npy")).cuda()
assert X.isfinite().all() and X.shape == (984, 12, 10, 5120)
Y = T.tensor(y, device="cuda").float()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(5120, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25)
        )
        self.att = nn.Sequential(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1))
        self.value = nn.Linear(256, 1)

    def forward(self, x, mode):
        h = self.proj(x)
        a = self.att(h).squeeze(-1).flatten(1)
        if mode == "mean":
            a = a * 0
        if mode == "mask" and self.training:
            ix = a.topk(12).indices
            a = a.scatter(
                1, ix, a.gather(1, ix).masked_fill(T.rand_like(ix.float()) < 0.5, -1e4)
            )
        w = a.softmax(1)
        v = self.value(h).flatten(1)
        z = (w * v).sum(1)
        loss = z.sum() * 0
        if self.training:
            q = 120 * w * (v - z[:, None].detach())
            if mode == "random":
                q = q[:, perm]
            if mode == "value":
                q = v
            if mode == "weight":
                q = 120 * w
            if mode.startswith("swap"):
                if mode == "swapRandom":
                    w = w[:, perm]
                    v = v[:, perm]
                W = w.reshape(-1, 12, 10)
                Q = (120 * w * (v - z[:, None])).reshape(-1, 12, 10)
                diff = Q.unsqueeze(3) - Q.unsqueeze(2)
                den = 1 + W.unsqueeze(3) - W.unsqueeze(2)
                loss = 0.05 * (diff / den.clamp_min(1e-6)).square().mean()
            else:
                q = q.reshape(len(x), -1, 120 if mode == "global" else 10)
                loss = 0.1 * (q - q.mean(2, keepdim=True)).square().mean()
        return z, loss


for c in centers:
    tr = T.tensor(np.where(groups != c)[0], device="cuda")
    te = T.tensor(np.where(groups == c)[0], device="cuda")
    d = np.load(f"preview/private_{c}.npz")
    b = T.tensor(d["offset"], device="cuda").float()
    sd, mu = T.std_mean(X[tr], (0, 1, 2))
    x = ((X - mu) / sd.clamp_min(1e-5)).clamp(-6, 6)
    for j, (seed, m) in enumerate(
        (s, m)
        for s in (17, 29, 43)
        for m in ["swap", "swapRandom", "random", "global", "value", "weight"]
    ):
        if j % 2 != gpu or Path(f"swap/private_{c}_{m}_{seed}.npz").exists():
            continue
        T.manual_seed(seed)
        perm = T.randperm(120, generator=T.Generator().manual_seed(seed + 100)).cuda()
        model = Net().cuda()
        opt = T.optim.AdamW(
            model.parameters(), lr=0.00012, weight_decay=0.02, fused=True
        )
        rng = np.random.default_rng(seed)
        T.cuda.reset_peak_memory_stats()
        T.cuda.synchronize()
        st = time.perf_counter()
        for epoch in range(20):
            for i in T.tensor(rng.permutation(len(tr)), device="cuda").split(64):
                ids = tr[i]
                z, reg = model(x[ids], m)
                loss = (
                    nn.functional.binary_cross_entropy_with_logits(z + b[ids], Y[ids])
                    + reg
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        T.cuda.synchronize()
        dur = time.perf_counter() - st
        peak = T.cuda.max_memory_allocated() / 2**20
        model.eval()
        with T.no_grad():
            pred = {}
            tim = {}
            for k in [3, 4, 6, 10]:
                gen = T.Generator(device="cuda").manual_seed(934)
                vals = []
                for rep in range(20 if k < 10 else 1):
                    ix = T.rand(len(te), 12, 10, device="cuda", generator=gen).argsort(
                        2
                    )[:, :, :k]
                    bag = x[
                        te[:, None, None],
                        T.arange(12, device="cuda")[None, :, None],
                        ix,
                    ]
                    vals.append(model(bag, m)[0] + b[te])
                pred[f"p{k * 12}"] = T.stack(vals).sigmoid().cpu().numpy()
                assert np.isfinite(pred[f"p{k * 12}"]).all()
                ev = [T.cuda.Event(enable_timing=True) for _ in range(22)]
                for e in ev:
                    e.record()
                    model(bag[:32], m)
                T.cuda.synchronize()
                tim[f"ms{k * 12}"] = np.median(
                    [a.elapsed_time(b1) for a, b1 in zip(ev[2:], ev[3:])]
                ) / min(32, len(te))
            np.savez(
                f"swap/private_{c}_{m}_{seed}.npz",
                **pred,
                **tim,
                seconds=dur,
                peak=peak,
                params=sum(p.numel() for p in model.parameters()),
            )
            print(c, m, seed, dur, flush=True)
