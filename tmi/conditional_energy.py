import torch as t
from torch import nn


class Head(nn.Module):
    def __init__(self, d, kind):
        super().__init__()
        self.kind = kind
        self.pos = nn.Parameter(t.zeros(10, d))
        self.G = nn.Linear(d, d)
        self.emb = nn.Parameter(t.randn(2, d) * 0.02)
        self.register_buffer("scale", t.eye(d))

    @t.no_grad()
    def estimate(self, res):
        x = res.reshape(-1, res.size(-1)).float()
        x = x - x.mean(0)
        cov = x.T @ x / len(x)
        sd = cov.diagonal().clamp_min(0.001)
        if self.kind == "diag":
            self.scale.copy_(t.diag(sd.rsqrt()))
        if self.kind == "maha":
            L = t.linalg.cholesky(0.75 * cov + 0.25 * t.diag(sd))
            self.scale.copy_(
                t.linalg.solve_triangular(
                    L, t.eye(len(sd), device=x.device), upper=False
                ).T
            )

    def forward(self, e, p, c):
        x = p + c + self.pos
        if self.kind in ("mlp", "linear"):
            u = self.G(e + x)
            if self.kind == "mlp":
                u = t.nn.functional.gelu(u)
            scores = u @ self.emb.T
            return scores[..., 1] - scores[..., 0], -scores
        base = self.G(x)

        def energy(j):
            mu = (
                self.emb[j] if self.kind == "prototype" else (base + self.emb[j]).tanh()
            )
            q = e - mu
            if self.kind in ("diag", "maha"):
                q = q @ self.scale
            return 0.5 * q.square().sum(-1)

        a, b = energy(0), energy(1)
        return a - b, t.stack([a, b], -1)
