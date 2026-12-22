"""Independent entry for conditional prediction and interval energy experiments."""

import torch as t
import numpy as np
import time, hashlib, json, sys, copy
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
from predictive_decomposition import Predict
from conditional_energy import Head
from interval_marginalization import Marginal
from study import groups, centers, y, expit
from phys_global import BASE

SEEDS = [17, 29, 43]
R = Path("private/pred")
R.mkdir(exist_ok=True)
DEFAULT = dict(
    d=128,
    mask="block",
    predict="patient",
    head="energy",
    pool="norm",
    loss="smooth",
    train="joint",
    lam=0.1,
    lr=0.00012,
    wd=0.02,
    drop=0.1,
    batch=64,
    signal="residual",
)


def config(**kw):
    return DEFAULT | kw


def configs():
    out = [config()]
    rng = np.random.default_rng(20261222)
    for i in range(39):

        def pick(l):
            return l[i % len(l)]

        out.append(
            config(
                d=pick([256, 128]),
                mask=pick(["single", "sparse", "block"]),
                predict=pick(["mean", "linear", "conv", "masked", "jepa", "patient"]),
                head=["linear", "mlp", "prototype", "diag", "maha", "energy"][
                    (i + i // 6) % 6
                ],
                pool=pick(
                    [
                        "mean",
                        "max",
                        "att",
                        "top",
                        "single",
                        "norm",
                        "sum",
                        "average",
                        "corr",
                        "background",
                        "random",
                        "multi",
                        "norm",
                    ]
                ),
                loss=["mse", "cos", "smooth"][(i // 2) % 3],
                train=pick(["joint", "frozen", "finetune", "ema", "joint"]),
                lam=[0, 0.01, 0.05, 0.1, 0.25, 0.5][(i + i // 6) % 6],
                lr=float(10 ** rng.uniform(-5, np.log10(0.0005))),
                wd=float(10 ** rng.uniform(-5, np.log10(0.05))),
                drop=float(rng.uniform(0, 0.4)),
                batch=int(rng.choice([32, 64, 128])),
            )
        )
    return out


def controls():
    q = {
        "core": config(),
        "unconditioned": config(predict="jepa"),
        "raw": config(signal="raw", lam=0),
        "residual_only": config(signal="alone"),
        "no_aux": config(lam=0),
    }
    for k, values in dict(
        predict=["mean", "linear", "conv", "masked"],
        head=["linear", "mlp", "prototype", "diag", "maha"],
        pool=[
            "mean",
            "max",
            "att",
            "top",
            "single",
            "sum",
            "average",
            "corr",
            "background",
            "random",
            "multi",
        ],
        train=["frozen", "finetune", "ema"],
        loss=["mse", "cos"],
        mask=["single", "sparse"],
    ).items():
        for v in values:
            q[k + "_" + v] = config(**{k: v})
    return q


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg["d"]
        self.predict = Predict(d, cfg)
        self.head = Head(d, cfg["head"])
        self.pool = Marginal(cfg["pool"])

    def forward(self, x, b, dup, swap=False):
        h, p, c = self.predict(x, b, swap, dup)
        e = h - p
        if self.cfg["signal"] == "raw":
            e = h
            p = p * 0
            c = c * 0
        if self.cfg["signal"] == "alone":
            c = c * 0
        d, E = self.head(e, p if self.cfg["signal"] != "alone" else p * 0, c)
        z, w = self.pool(d)
        return b + z, h, p, e, d, w, E


def masks():
    a = json.loads((BASE / "PACKED_FRAME_INDEX.json").read_text())
    idx = np.array([v["cache"] for v in a]).reshape(984, 12, 10)
    return t.tensor(idx[:, :, :, None] != idx[:, :, None, :], device="cuda")


class Data:
    def __init__(self, c, h):
        with np.load(f"private/data/{c}_{h}.npz") as d:
            self.tr = d["tr"]
            self.te = d["te"]
            self.x = t.tensor(d["x"], device="cuda").float()
            self.b = t.tensor(d["b"], device="cuda", dtype=t.float32)
        assert not (groups[self.tr] == c).any() and np.array_equal(
            self.te, np.flatnonzero(groups == (c if h == "outer" else h))
        )
        self.Y = t.tensor(y, device="cuda", dtype=t.float32)


def train(data, dup, cfg, seed, epochs, external=False, details=False):
    t.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(cfg).cuda()
    x, b, Y = data.x[..., : cfg["d"]], data.b, data.Y
    tr, te = data.tr, data.te
    opt = t.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"], fused=True
    )

    def forward(ix):
        return model(x[ix], b[ix], dup[ix])

    def objective(o):
        h, p = o[1:3]
        if cfg["loss"] == "cos":
            return 1 - F.cosine_similarity(p, h, dim=-1).mean()
        if cfg["loss"] == "mse":
            return (h - p).square().mean()
        return F.smooth_l1_loss(p, h)

    def step(loss):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        model.predict.enc.update()

    def batches():
        order = rng.permutation(tr)
        for j in range(0, len(tr), cfg["batch"]):
            yield order[j : j + cfg["batch"]]

    if cfg["train"] in ["frozen", "finetune"]:
        if cfg["predict"] not in ["linear", "mean"]:
            for _ in range(3):
                for ix in batches():
                    step(objective(forward(ix)))
        if cfg["train"] == "frozen":
            model.predict.requires_grad_(False)
    if cfg["head"] in ["diag", "maha"] or cfg["pool"] in ["corr", "background"]:
        model.eval()
        with t.no_grad():
            bg = tr[y[tr] == 0]
            model.head.estimate(forward(tr)[3])
            model.pool.estimate(forward(bg)[4])
    best = -1
    age = 0
    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        if cfg["train"] == "frozen":
            model.predict.eval()
        losses = []
        for ix in batches():
            o = forward(ix)
            loss = F.binary_cross_entropy_with_logits(o[0], Y[ix]) + cfg[
                "lam"
            ] * objective(o)
            step(loss)
            losses.append(loss.detach())
        history.append(float(t.stack(losses).mean()))
        if not np.isfinite(history[-1]):
            raise ValueError("nonfinite training")
        if not external:
            model.eval()
            with t.no_grad():
                score = roc_auc_score(y[te], forward(te)[0].cpu().numpy())
            if score > best:
                best = score
                state = copy.deepcopy(model.state_dict())
                age = 0
                selected = epoch
            else:
                age += 1
            if age >= 12:
                break
    if not external:
        model.load_state_dict(state)
    else:
        selected = epochs
    model.eval()
    with t.no_grad():
        z, h, p, e, d, w, E = forward(te)
        result = dict(
            ids=te,
            z=z.cpu().numpy(),
            epochs=selected,
            history=history,
            seconds=time.time() - start,
            params=sum(v.numel() for v in model.parameters() if v.requires_grad),
        )
        assert t.isfinite(z).all()
        if details:
            order = t.rand(
                len(te),
                12,
                10,
                device=x.device,
                generator=t.Generator(device="cuda").manual_seed(701),
            ).argsort(-1)
            u = x[te].gather(2, order[..., None].expand_as(x[te]))
            m = (
                dup[te]
                .gather(2, order[..., None].expand_as(dup[te]))
                .gather(3, order[:, :, None].expand_as(dup[te]))
            )
            result.update(
                shuffle=model(u, b[te], m)[0].cpu().numpy(),
                swap=model(x[te], b[te], dup[te], True)[0].cpu().numpy(),
                prior=b[te].cpu().numpy(),
                energy=E.cpu().numpy(),
                score=d.cpu().numpy(),
            )
            if w is not None:
                w = w.view(-1, 12, 55)
                result.update(
                    posterior=w.cpu().numpy(),
                    site=w.sum(2).cpu().numpy(),
                    length=(
                        w.sum(1) @ F.one_hot(model.pool.length.long() - 1, 10).float()
                    )
                    .cpu()
                    .numpy(),
                )
            v = p.flatten(0, 2)
            res = e.flatten(0, 2)
            s = t.linalg.eigvalsh(t.cov(v.T)).clamp_min(1e-9)
            s /= s.sum()
            result.update(
                mse=e.square().mean((0, 1, 3)).cpu().numpy(),
                cos=F.cosine_similarity(h, p, dim=-1).mean().item(),
                rank=(-s @ t.log(s)).exp().item(),
                pred_var=v.var(0).mean().item(),
                res_mean=e.mean().item(),
                res_var=res.var(0).mean().item(),
                corr=t.corrcoef(t.stack([v.flatten(), res.flatten()]))[0, 1].item(),
                zero_mse=h.square().mean().item(),
            )
    return result


def test():
    for device in ["cpu", "cuda"]:
        x = t.randn(3, 12, 10, 128, device=device)
        b = t.randn(3, device=device)
        for mode in ["single", "block", "sparse"]:
            m = Model(config(mask=mode)).to(device).eval()
            p = m.predict(x, b)[1]
            v = x.clone()
            v[:, 3, 6] += 99
            t.testing.assert_close(p[:, 3, 6], m.predict(v, b)[1][:, 3, 6])
            d = t.randn(3, 12, 10, device=device, requires_grad=True)
            sums = m.pool.sums(d)
            ref = t.stack(
                [d[:, :, i : j + 1].sum(2) for i in range(10) for j in range(i, 10)], 2
            )
            t.testing.assert_close(sums, ref)
            z, w = m.pool(d)
            t.testing.assert_close(w.sum(1), t.ones_like(z))
            z.sum().backward()
            assert t.isfinite(d.grad).all()
    print("PASS masks, intervals, normalized prior, gradients")


if __name__ == "__main__":
    test()
    D = Data(centers[0], centers[1])
    du = masks()
    for k, cf in controls().items():
        r = train(D, du, cf, 17, 3)
        print(k, r["history"], np.std(r["z"]), flush=True)
