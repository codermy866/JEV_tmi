"""Run in tmi. Requires study.py and original caches. Compare calibrated minus references."""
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


METHODS = ["ABMIL","fullvar","weighted","oct_only","interval","random_interval","train_shuffle","calibrated"]
REFS = METHODS[:-1]
SETTINGS = ["full120","reverse","shuffle","blocks","oct_shuffle","random36","prior"]

class Scan(Net):
    def __init__(self, d, m):
        super().__init__(d)
        self.m=m
        self.head=nn.Linear(3,1,bias=False)
        nn.init.zeros_(self.head.weight)
        gen=T.Generator().manual_seed(20261221)
        self.register_buffer("orders",T.rand(16,10,generator=gen).argsort(-1))

    def score(self,a,v,ix=None):
        # ix retains original acquisition positions. Sparse tests use only observed frames.
        if ix is not None:
            a,v=a.gather(2,ix),v.gather(2,ix)
        w,z=pool(a,v)
        if self.m not in ("interval","random_interval","train_shuffle","calibrated"):
            return z
        # Compare maximum signed deletion effects for identical window lengths.
        # Canonical sorting makes the Monte Carlo reference independent of input order.
        q=w*(v-z[:,None,None])
        rank=v.argsort(-1)
        order=self.orders if v.size(-1)==10 else self.orders[:,:v.size(-1)].argsort(-1)
        def arrange(x):
            return T.cat([x.unsqueeze(2), x.gather(2,rank)[:,:,order]],2)
        Q,W=arrange(q),arrange(w)
        features=[]
        for k in (2,3,4):
            if k>v.size(-1):
                features.append(T.zeros_like(w[:,:,0]))
                continue
            def windows(t):
                return t.unfold(-1,k,1).sum(-1)
            effect=120/k*windows(Q)/(1-windows(W)).clamp_min(1e-6)
            peak=effect.amax(-1)
            real=peak[:,:,0]
            null=peak[:,:,1:].mean(-1)
            if self.m in ("calibrated","train_shuffle"):
                real=real-null
            elif self.m=="random_interval":
                real=null
            features.append(real)
        # Smooth maximum over sites. Retain the single-frame base pathway.
        f=T.stack(features,-1)
        return z+self.head((f.softmax(1)*f).sum(1)).squeeze(-1)

@T.no_grad()
def evaluate(model,x,b,reps):
    model.eval()
    a,v=model(x)
    n=len(x)
    gen=T.Generator(device=x.device).manual_seed(934)
    result={k:[] for k in SETTINGS}
    if model.m=="oct_only":
        offset=T.zeros_like(b)
    else:
        offset=b
    def add(key,z):
        result[key].append((z+offset).sigmoid().cpu().numpy())
    z=model.score(a,v)
    add("full120",z)
    add("reverse",model.score(a.flip(2),v.flip(2)))
    result["prior"].append(b.sigmoid().cpu().numpy())
    for _ in range(reps):
        ix=T.rand(a.shape,device=x.device,generator=gen).argsort(-1)
        add("shuffle",model.score(a,v,ix))
        blocks=T.rand(n,12,5,device=x.device,generator=gen).argsort(-1)
        pair=T.stack([2*blocks,2*blocks+1],-1).flatten(2)
        add("blocks",model.score(a,v,pair))
        add("oct_shuffle",z[T.randperm(n,device=x.device,generator=gen)])
        # Reduced-budget stress test: intervals in observed rank, not physical distance.
        add("random36",model.score(a,v,ix[:,:,:3].sort(-1).values))
    return {k:np.stack(t) for k,t in result.items()}

def check():
    T.manual_seed(1)
    x=T.randn(4,12,10,16)
    for m in METHODS:
        model=Scan(16,m).eval()
        model.head.weight.data.fill_(.2)
        a,v=model(x)
        z=model.score(a,v)
        T.testing.assert_close(z,model.score(a.flip(2),v.flip(2)),atol=1e-5,rtol=1e-5)
        if m=="calibrated":
            assert (z-model.score(a,v,T.rand_like(a).argsort(2))).abs().max()>1e-6
        z.sum().backward()
        assert all(T.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert all(np.isfinite(t).all() for t in evaluate(model,x,T.zeros(4),2).values())
    print("CPU checks passed")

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
            model = Scan(x.size(-1),m).to(device)
            opt = T.optim.AdamW(
                model.parameters(), lr=0.00012, weight_decay=0.02, fused=X.is_cuda
            )
            for epoch in range(epochs):
                order = rng.permutation(tr)
                for start in range(0, len(tr), 64):
                    ids = order[start : start + 64]
                    a, v = model(x[ids])
                    if m=="train_shuffle":
                        a,v=a[:,:,perm],v[:,:,perm]
                    w, z = pool(a, v)
                    loss = F.binary_cross_entropy_with_logits(
                        model.score(a,v) + (0 if m=="oct_only" else b[ids]), y[ids]
                    ) + penalty(w, v, z, "weighted" if m=="weighted" else ("ABMIL" if m=="ABMIL" else "fullvar"), edges[ids], perm)
                    if not T.isfinite(loss):
                        raise ValueError((c, seed, m, epoch))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            pred=evaluate(model,x[te],b[te],reps)
            if not all(np.isfinite(p).all() for p in pred.values()):
                raise ValueError(path)
            np.savez_compressed(path,idx=te,y=y[te].cpu().numpy(),**pred)
            print("finished",c,seed,m,flush=True)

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
                        if name in SETTINGS:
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
                [paired[c, "calibrated", name] - paired[c, ref, name] for c in centers], 0
            )
            comparisons.append(
                dict(
                    setting=name,
                    ref=ref,
                    delta=summary.loc[("calibrated", name), "auc"]
                    - summary.loc[(ref, name), "auc"],
                    lo=np.quantile(diff, 0.025),
                    hi=np.quantile(diff, 0.975),
                )
            )
    for name in SETTINGS[1:]:
        m="calibrated"
        diff=np.mean([paired[c,m,"full120"]-paired[c,m,name] for c in centers],0)
        comparisons.append(dict(setting="full120",ref=m+"_"+name,
            delta=summary.loc[(m,"full120"),"auc"]-summary.loc[(m,name),"auc"],
            lo=np.quantile(diff,.025),hi=np.quantile(diff,.975)))
    pd.DataFrame(comparisons).to_csv(out/"paired.csv",index=False)
    print(summary.xs("full120",level=1))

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

    out = args.out or Path("private") / ("interval_" + args.mode)
    seeds = [17] if args.mode == "pilot" else [17, 29, 43]
    methods=METHODS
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
