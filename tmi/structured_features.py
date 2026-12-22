"""Source-fold baselines and matched feature controls."""

import copy, sys
from structured_base import (
    T,
    F,
    Net,
    nn,
    fit,
    device,
    loadX,
    split,
    centers,
    y,
    np,
    loc,
    pd,
    D,
    SEEDS,
)

sys.path.insert(0, "private/lit/MAMMOTH/src")
from mammoth import Mammoth

FEAT = ["linear", "mlp", "resmlp", "mammoth", "matched", "asmil"]
MECH = ["L2", "jac", "regroup"]


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = Mammoth(
            5120,
            256,
            num_experts=8,
            num_slots=3,
            num_heads=4,
            slot_dim=192,
            keep_slots=False,
            device="cuda",
        )

    def forward(self, x):
        return self.m(x.flatten(1, 2)).view(len(x), 12, 10, 256)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 256))

    def forward(self, x):
        return x + self.f(x)


class Controls:
    def __init__(self, data):
        self.data = data

    def make(self, key):
        name = key.removeprefix("oct_")
        m = Net(5120)
        if name == "linear":
            m.proj = nn.Sequential(nn.Linear(5120, 256), nn.Dropout(0.25))
        if name == "resmlp":
            m.proj.append(Residual())
        if name == "matched":
            m.proj[0] = nn.Sequential(
                nn.Linear(5120, 245), nn.GELU(), nn.Linear(245, 256)
            )
        if name == "mammoth":
            m.proj[0] = MoE()
        self.net = m.cuda()
        if name == "asmil":
            self.ema = copy.deepcopy(m).requires_grad_(False).eval()
        self.group = T.randperm(
            120, device="cuda", generator=T.Generator(device="cuda").manual_seed(17)
        )
        return self.net

    def objective(self, key, ix, w, v, z, Y, a, ep):
        b = self.data[4][ix]
        s = z if key.startswith("oct_") else b + z
        reg = z.mean() * 0
        if key == "L2":
            reg = 1e-4 * sum(q.square().sum() for q in self.net.parameters())
        if key in ["jac", "regroup"]:
            q = 120 * w * (v - z[:, None, None])
            reg = 0.5 * (
                q.square().mean()
                if key == "jac"
                else q.flatten(1)[:, self.group]
                .view_as(q)
                .var(2, unbiased=False)
                .mean()
            )
        if key.endswith("asmil"):
            with T.no_grad():
                att = self.ema(self.data[2][ix])[0].flatten(1).softmax(1)
                T._foreach_lerp_(
                    list(self.ema.parameters()), list(self.net.parameters()), 0.001
                )
            reg = -(att * a.flatten(1).log_softmax(1)).mean()
        return F.binary_cross_entropy_with_logits(s, Y[ix]), reg

    def diagnostics(self):
        return {}


def run(worker):
    device()
    X = loadX()
    for j, (c, h) in enumerate((c, h) for c in centers for h in centers if h != c):
        if j % 2 != worker:
            continue
        data = split(X, c, h)
        ex = Controls(data)
        for m in MECH + FEAT + ["oct_" + v for v in FEAT]:
            fit(data, c, h, m, 17, ex)
        del data, ex


if __name__ == "__main__":
    run(int(sys.argv[1]))
