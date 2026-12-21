"""Factorial study of decision utility and context stability. Run in tmi."""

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



import itertools
from sklearn.metrics import roc_curve
FLAGS = 'EALUC'
def name(bits):
    return ''.join(f for f,b in zip(FLAGS,bits) if b) or 'base'
GRID = [name(b) for b in itertools.product([0,1],repeat=5)]
METHODS = ['ABMIL','fullvar'] + GRID + ['fixed','adaptive','EUCfixed','EUCadaptive','uniform','EUCvar','EUCold','EUCgate']
SETTINGS = ['full120','reverse','shuffle','oct_shuffle','random36','prior']

class Factor(Net):
    def __init__(self,d,m):
        super().__init__(d)
        self.m=m
        self.flags = '' if m in ['ABMIL','fullvar','fixed','adaptive','base'] else m
        # Same initialization order in all arms. Inactive parameters get no gradients.
        self.down=nn.Linear(d,32,bias=False)
        self.up=nn.Parameter(T.randn(4,8,256)*0.02)
        self.route=nn.Linear(256,4)
        self.gate=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,1))
        self.local=nn.Parameter(T.tensor(-2.0))

    def encode(self,x):
        h=self.proj(x)
        if 'E' in self.flags or self.m=='uniform':
            g=self.route(h).softmax(-1) if self.m!='uniform' else 0.25
            e=T.einsum('bstkr,krd->bstkd',self.down(x).unflatten(-1,(4,8)),self.up)
            h=h+(e*(g.unsqueeze(-1) if T.is_tensor(g) else g)).sum(-2)
        return self.att(h).squeeze(-1), self.value(h).squeeze(-1)

    def read(self,a,v,b):
        # b is a fixed source-only clinical/colposcopy logit.
        if 'A' in self.flags:
            w=a.sigmoid().clamp_min(1e-7)
            w=w/w.sum((1,2),keepdim=True)
        else:
            w=a.flatten(1).softmax(1).reshape_as(a)
        if 'L' in self.flags:
            # Local high-response pooling within each site, equal site mass.
            local=(4*v).softmax(-1)/v.size(1)
            w=w.lerp(local,self.local.sigmoid())
        mass=w.sum(-1)
        contrib=(w*v).sum(-1)
        z=contrib.sum(-1)
        q=w.numel()/len(w)*w*(v-z[:,None,None])
        removed=(z[:,None]-contrib)/(1-mass).clamp_min(1e-6)
        delta=z[:,None]-removed
        prior=b[:,None].expand_as(mass)
        logit=z+b
        gate=None
        if 'U' in self.flags:
            features=T.stack([prior,mass,contrib,delta],-1)
            gate=self.gate(features).squeeze(-1)
            # A neutral gate leaves the base risk unchanged.
            logit=logit+(gate.tanh()*contrib).sum(-1)
        return logit,q,w,gate,z,removed

    def objective(self,x,b,y,ix):
        a,v=self.encode(x)
        pred,q,w,g,z,removed=self.read(a,v,b)
        loss=F.binary_cross_entropy_with_logits(pred,y)
        if self.m in ['fullvar','EUCvar','EUCold']:
            loss=loss+0.1*q.var(-1,unbiased=False).mean()
        if g is not None and self.m!='EUCgate':
            # Training-only self-distilled benefit, using ungated site deletions.
            with T.no_grad():
                bce=F.binary_cross_entropy_with_logits
                gain=bce(removed+b[:,None],y[:,None].expand_as(removed),reduction='none')-bce(z+b,y,reduction='none')[:,None]
            loss=loss+0.1*F.smooth_l1_loss(g.tanh(),(12*gain).tanh())
        if 'A' in self.flags or ('C' in self.flags and self.m!='EUCold'):
            _,sub,sw,*_=self.read(a.gather(2,ix),v.gather(2,ix),b)
            if 'A' in self.flags:
                anchor=w.detach().gather(2,ix)
                anchor=anchor/anchor.sum((1,2),keepdim=True)
                loss=loss+0.1*(anchor*(anchor.clamp_min(1e-9).log()-sw.clamp_min(1e-9).log())).sum((1,2)).mean()
            if 'C' in self.flags and self.m!='EUCold':
                loss=loss+0.1*F.smooth_l1_loss(sub,q.detach().gather(2,ix))
        return loss

def step(net,opt,x,b,y,ix):
    opt.zero_grad(set_to_none=True)
    state=T.get_rng_state() if not x.is_cuda else T.cuda.get_rng_state()
    loss=net.objective(x,b,y,ix)
    loss.backward()
    if net.m.endswith(('fixed','adaptive')):
        # Fixed prior has no gradient. Adapt only the OCT perturbation radius.
        rho=0.05
        if net.m.endswith('adaptive'):
            rho=rho*(0.5+(2*b.sigmoid()-1).abs().mean())
        params=[p for p in net.parameters() if p.grad is not None]
        scale=rho/T.stack([p.grad.norm() for p in params]).norm().clamp_min(1e-8)
        copies=[p.detach().clone() for p in params]
        with T.no_grad():
            for p in params:
                p.add_(p.grad*scale)
        if x.is_cuda:
            T.cuda.set_rng_state(state)
        else:
            T.set_rng_state(state)
        opt.zero_grad(set_to_none=True)
        try:
            loss=net.objective(x,b,y,ix)
            loss.backward()
        finally:
            with T.no_grad():
                for p,old in zip(params,copies):
                    p.copy_(old)
    if not loss.isfinite():
        raise FloatingPointError(net.m)
    T.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
    opt.step()

@T.no_grad()
def predict(net,x,b,inner,reps):
    net.eval()
    a,v=net.encode(x)
    def prob(a,v):
        return net.read(a,v,b)[0].sigmoid().cpu().numpy()
    result={'full120':prob(a,v)[None]}
    if inner:
        return result
    result.update(reverse=prob(a.flip(2),v.flip(2))[None],prior=b.sigmoid().cpu().numpy()[None])
    gen=T.Generator(device=x.device).manual_seed(934)
    bags={k:[] for k in ['shuffle','oct_shuffle','random36']}
    for _ in range(reps):
        ix=T.rand(a.shape,device=x.device,generator=gen).argsort(-1)
        for k,n in [('shuffle',10),('random36',3)]:
            j=ix[:,:,:n]
            bags[k].append(prob(a.gather(2,j),v.gather(2,j)))
        j=T.randperm(len(a),device=x.device,generator=gen)
        bags['oct_shuffle'].append(prob(a[j],v[j]))
    return dict(result,**{k:np.stack(t) for k,t in bags.items()})

def check(device='cpu'):
    T.manual_seed(17)
    x=T.randn(5,12,10,16,device=device)
    b=T.randn(5,device=device)
    y=(T.arange(5,device=device)%2).float()
    ix=T.rand(5,12,10,device=device).argsort(-1)[:,:,:6]
    for m in METHODS:
        net=Factor(16,m).to(device)
        step(net,T.optim.AdamW(net.parameters()),x,b,y,ix)
        out=predict(net,x,b,False,2)
        assert all(np.isfinite(v).all() for v in out.values())
        np.testing.assert_allclose(out['full120'],out['shuffle'][:1],atol=2e-5)
        a,v=net.encode(x)
        _,_,w,_,_,removed=net.read(a,v,b)
        direct=(w[:,1:]*v[:,1:]).sum((1,2))/w[:,1:].sum((1,2))
        T.testing.assert_close(direct,removed[:,0],atol=1e-5,rtol=1e-5)
    print('Passed',len(METHODS),'arms',device)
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
            np.testing.assert_allclose(d["full120"], d["reverse"], atol=2e-5)
    return True


def fold(X, y, tr, te, b, c, out, seeds, methods, epochs, reps):
    inner = "__" in c
    truth = y.cpu().numpy()
    device = X.device
    sd, mu = T.std_mean(X[tr], (0, 1, 2))
    x = ((X - mu) / sd.clamp_min(1e-5)).clamp(-6, 6)
    for seed in seeds:
        for m in methods:

            path = out / f"private_{c}_{seed}_{m}.npz"
            if cached(path, te, truth, inner, reps):
                continue
            started = time.monotonic()
            stream = T.Generator(device=device).manual_seed(10007 + seed)
            T.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Factor(x.size(-1), m).to(device)
            opt = T.optim.AdamW(
                model.parameters(), lr=0.00012, weight_decay=0.02, fused=X.is_cuda
            )
            for epoch in range(epochs):
                order = rng.permutation(tr)
                for start in range(0, len(tr), 64):
                    ids = order[start : start + 64]
                    ix=T.rand(len(ids),12,10,device=device,generator=stream).argsort(-1)[:,:,:6]
                    step(model,opt,x[ids],b[ids],y[ids],ix)
            pred=predict(model,x[te],b[te],inner,reps)
            if not all(np.isfinite(p).all() for p in pred.values()):
                raise ValueError(path)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                idx=te,
                y=truth[te],
                seconds=time.monotonic() - started,
                peak=T.cuda.max_memory_allocated() if X.is_cuda else 0,
                **pred,
            )
            cached(tmp, te, truth, inner, reps)
            tmp.replace(path)
            print("finished", c, seed, m, flush=True)



def threshold(out, c, centers, seed, m, groups, y):
    ps = []
    ys = []
    for h in centers:
        if h == c:
            continue
        path = out / f"private_{c}__{h}_{seed}_{m}.npz"
        if not path.exists():
            return np.nan, np.nan, np.nan
        with np.load(path) as f:
            idx = np.flatnonzero(groups == h)
            np.testing.assert_array_equal(f["idx"], idx)
            np.testing.assert_array_equal(f["y"], y[idx])
            ys.extend(f["y"])
            ps.extend(f["full120"][0])
    fp, tp, t = roc_curve(ys, ps, drop_intermediate=False)
    i = np.flatnonzero(tp >= 0.9)[0]
    return t[i], tp[i], 1 - fp[i]


def report(out, centers, seeds, methods):
    from study import groups, y


    rows = []
    thresholds = []
    audits = []
    mat = {}
    rng = np.random.default_rng(543)
    for c in centers:
        ids = np.flatnonzero(groups == c)
        Y = y[ids]
        pos = Y == 1
        neg = ~pos

        def counts(n):
            return rng.multinomial(n, np.ones(n) / n, 2000) / n

        U, V = counts(pos.sum()), counts(neg.sum())
        for m in methods:
            pooled = {}
            for seed in seeds:
                t, ss, sp = threshold(out, c, centers, seed, m, groups, y)
                with np.load(out / f"private_{c}_{seed}_{m}.npz") as f:
                    np.testing.assert_array_equal(f["idx"], ids)
                    np.testing.assert_array_equal(f["y"], Y)
                    full = f["full120"]
                    assert (
                        np.isfinite(full).all()
                        and np.max(abs(full - f["reverse"])) < 2e-5
                    )
                    audits.append(
                        dict(
                            center=c,
                            method=m,
                            seed=seed,
                            seconds=float(f["seconds"]),
                            peak_mib=float(f["peak"]) / 2**20,
                        )
                    )
                    for setting in SETTINGS:
                        if setting == "prior" and m != "ABMIL":
                            continue
                        name = "prior" if setting == "prior" else m
                        st = "full120" if setting == "prior" else setting
                        p = f[setting]
                        cls = p >= 0.5
                        if name != "prior":
                            thresholds.append(
                                dict(
                                    center=c,
                                    seed=seed,
                                    method=m,
                                    setting=st,
                                    source="inner_LOCO_full120"
                                    if np.isfinite(t)
                                    else "missing",
                                    threshold=t,
                                    source_sens=ss,
                                    source_spec=sp,
                                    sens=(p[:, pos] >= t).mean()
                                    if np.isfinite(t)
                                    else np.nan,
                                    spec=(p[:, neg] < t).mean()
                                    if np.isfinite(t)
                                    else np.nan,
                                )
                            )
                        base = p if name == "prior" else full
                        rows.append(
                            dict(
                                center=c,
                                seed=seed,
                                method=name,
                                setting=st,
                                auc=np.mean([roc_auc_score(Y, q) for q in p]),
                                ap=np.mean([average_precision_score(Y, q) for q in p]),
                                brier=((p - Y) ** 2).mean(),
                                sens=cls[:, pos].mean(),
                                spec=1 - cls[:, neg].mean(),
                                mae=abs(p - base).mean(),
                                flip=(cls != (base >= 0.5)).mean(),
                            )
                        )
                        diff = p[:, pos, None] - p[:, None, neg]
                        key = (name, st)
                        pooled[key] = pooled.get(key, 0) + (
                            (diff > 0) + 0.5 * (diff == 0)
                        ).mean(0) / len(seeds)
            for key, A in pooled.items():
                mat[c, key] = ((U @ A) * V).sum(1)
    df = pd.DataFrame(rows)
    assert len(df) == len(centers) * len(seeds) * (
        len(methods) * (len(SETTINGS) - 1) + 1
    )
    assert np.isfinite(df.select_dtypes("number")).all().all()
    by = df.drop(columns="seed").groupby(["method", "setting", "center"]).mean()
    summary = by.groupby(level=[0, 1]).mean()
    summary["worst_auc"] = by.auc.groupby(level=[0, 1]).min()
    pairs = []

    def compare(m, ref, setting="full120", other="full120"):
        l = (m, setting)
        r = (ref, other)
        delta = by.loc[l].auc - by.loc[r].auc
        z = np.mean([mat[c, l] - mat[c, r] for c in centers], axis=0)
        pairs.append(
            dict(
                method=m,
                setting=setting,
                ref=ref,
                ref_setting=other,
                delta=delta.mean(),
                lo=np.quantile(z, 0.025),
                hi=np.quantile(z, 0.975),
                wins=(delta > 0).sum(),
            )
        )

    for m in methods:
        if m!='fullvar':
            compare(m,'fullvar')
            compare(m,'fullvar','random36','random36')
        compare(m,'prior')
        compare(m,m,other='oct_shuffle')
    for ref in ['EU','EC','UC','EUCgate','EUCvar','EUCold','EALUC']:
        compare('EUC',ref)
    for a,b in [('adaptive','fixed'),('EUCadaptive','EUCfixed'),('E','uniform')]:
        compare(a,b)
    effects=[]
    for order in (1,2):
        for cols in itertools.combinations(FLAGS,order):
            weights={m:(-1)**sum(f not in m for f in cols)/2**(5-order) for m in GRID}
            for setting in ('full120','random36'):
                z=np.mean([sum(w*mat[c,(m,setting)] for m,w in weights.items()) for c in centers],0)
                delta=sum(w*summary.loc[(m,setting),'auc'] for m,w in weights.items())
                effects.append(dict(factor=''.join(cols),setting=setting,delta=delta,
                    lo=np.quantile(z,.025),hi=np.quantile(z,.975)))
    pd.DataFrame(effects).to_csv(out/'effects.csv',index=False)
    for file, data in [
        ("detail", df),
        ("by_center", by.reset_index()),
        ("summary", summary.reset_index()),
        ("paired", pd.DataFrame(pairs)),
        ("thresholds", pd.DataFrame(thresholds)),
        ("robustness", summary.reset_index().query("setting!='full120'")),
        ("audit", pd.DataFrame(audits)),
    ]:
        tmp = out / (file + ".tmp")
        data.to_csv(tmp, index=False)
        tmp.replace(out / (file + ".csv"))
    print("Verified all outer cases and settings", len(df), flush=True)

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

    out = args.out or Path("private") / ("factorial_" + args.mode)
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
                    if held:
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
                    os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str,range(args.gpus)))).split(",")[args.worker],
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

