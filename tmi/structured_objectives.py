"""Training-source covariance and within-batch conditional comparisons."""

from structured_base import T, nn, np, groups, y, Net, F, P

DIRECTIONS = [
    "diagonal",
    "empirical",
    "shrink",
    "random",
    "rotation",
    "shuffled",
    "online",
]
PAIRS = [
    "ordinary",
    "cond05",
    "cond20",
    "cond50",
    "randpair",
    "permrisk",
    "same",
    "cross",
    "clinical",
]
COND = ["first", "newton", "recon"] + PAIRS
RANK = ["rank_unit", "rank_true", "cond_robust", "rank_random", "rank_scaled"]


def matrix(S):
    S = S.double()
    eye = T.eye(120, dtype=S.dtype, device=S.device)
    gen = T.Generator(device=S.device).manual_seed(1707)
    r = T.randn(120, 120, generator=gen, device=S.device, dtype=S.dtype)
    q = T.linalg.qr(r).Q
    p = T.randperm(120, device=S.device, generator=gen)
    A = r @ r.T
    return {
        k: v.float()
        for k, v in dict(
            unit=eye,
            diagonal=S.diag().diag(),
            empirical=S,
            shrink=0.8 * S + 0.2 * eye,
            random=120 * A / A.trace(),
            rotation=q @ S @ q.T,
            shuffled=S[p][:, p],
        ).items()
    }


def signal(w, v, z):
    g = w * (v - z[:, None, None])
    return (g - g.mean(2, True)).flatten(1)


def bind(data, c, h):
    tr, te, x, edge, b, bi, cov = data
    with np.load(P / f"{c}_{h}_reference.npz") as f:
        M = matrix(T.tensor(f["S"], device="cuda"))
        delta = T.tensor(f["delta"], device="cuda")
        np.testing.assert_allclose(f["b"], b.cpu().numpy(), atol=1e-6)
    return M, delta


class Objective:
    def __init__(self, data, c, h):
        self.data = data
        tr, te, x, edge, b, bi, cov = data
        self.M, self.delta = bind(data, c, h)
        self.b = b
        self.cov = cov
        self.grp = T.tensor(np.unique(groups, return_inverse=True)[1], device="cuda")
        a = b[tr[y[tr] == 1]]
        d = b[tr[y[tr] == 0]]
        self.tau = (a[:, None] - d).abs().median().clamp_min(0.01)
        self.scale = T.cdist(cov[tr], cov[tr]).median().clamp_min(0.01)
        self.perm = b.clone()
        self.perm[tr] = b[np.random.default_rng(510).permutation(tr)]
        self.eps = self.delta[tr].norm(dim=1).median()
        self.gen = T.Generator(device="cuda").manual_seed(111)

    def make(self, key):
        self.trace = []
        self.online = self.M["shrink"].clone()
        return Net(5120).cuda()

    def objective(self, key, ix, w, v, z, Y, a, ep):
        b = self.b[ix]
        target = Y[ix]
        s = b + z
        p = b.sigmoid()
        loss = F.binary_cross_entropy_with_logits(s, target)
        zero = z.sum() * 0
        if key == "first":
            return 0.5 * (z - (target - p)).square().mean(), zero
        if key == "newton":
            cur = p * (1 - p) + 0.02
            raw = (target - p) / cur
            self.trace.append(
                T.stack([(raw.abs() > 5).float().mean(), raw.abs().max()]).detach()
            )
            return 0.5 * (cur * (z - raw.clamp(-5, 5)).square()).mean(), zero
        if key == "recon":
            py = T.where(target.bool(), p, 1 - p)
            return loss, (
                (1 - py)
                * F.binary_cross_entropy_with_logits(z, target, reduction="none")
            ).mean()
        reg = zero
        parts = key.split("+")
        if parts[0] in DIRECTIONS + ["unit"]:
            g = signal(w, v, z)
            if parts[0] == "online":
                # Only the covariance estimate of the frozen perturbations is updated by minibatch.
                with T.no_grad():
                    d = self.delta[ix]
                    d = d - d.mean(0)
                    S = d.T @ d
                    self.online.lerp_(
                        0.8 * 120 * S / S.trace().clamp_min(0.0001)
                        + 0.2 * self.M["unit"],
                        0.05,
                    )
                M = self.online
            else:
                M = self.M[parts[0]]
            reg = 60 * ((g @ M) * g).sum(1).mean()
            if len(parts) == 1:
                return loss, reg
            key = parts[1]
        uniform = key in ("ordinary", "rank_unit", "rank_true")
        B = b if key != "permrisk" else self.perm[ix]
        gap = (B[:, None] - B).abs()
        weight = T.ones_like(gap) if uniform else (-0.5 * (gap / self.tau) ** 2).exp()
        if key == "clinical":
            weight = (
                -0.5 * (T.cdist(self.cov[ix], self.cov[ix]) / self.scale) ** 2
            ).exp()
        if key == "randpair":
            weight = (
                T.rand(gap.shape, generator=self.gen, device="cuda") < 0.25
            ).float()
        if key in ["same", "cross"]:
            C = self.grp[ix]
            weight = weight * ((C[:, None] == C) == (key == "same"))
        valid = target[:, None] * (1 - target)
        weight = weight * valid
        # Cap the number of comparisons per patient at 16 on both sides.
        if len(ix) > 16:
            r = T.rand(gap.shape, generator=self.gen, device="cuda") * (weight > 0)
            weight = (
                weight
                * (r >= r.topk(16, 1).values[:, -1:])
                * (r >= r.topk(16, 0).values[-1:, :])
            )
        weight = weight / weight.sum().clamp_min(1e-10)
        margin = s[:, None] - s
        if key in ["rank_true", "rank_unit", "cond_robust", "rank_random"]:
            g = signal(w, v, z)
            M = self.M[
                {"rank_unit": "unit", "rank_random": "rotation"}.get(key, "shrink")
            ]
            u = (((g @ M) * g).sum(1).clamp_min(0) + 1e-12).sqrt()
            margin = margin - self.eps * (u[:, None] + u)
        rank = (weight * F.softplus(-margin)).sum()
        if key == "rank_scaled":
            g = signal(w, v, z)
            u = (((g @ self.M["shrink"]) * g).sum(1).clamp_min(0) + 1e-12).sqrt()
            rob = (weight * F.softplus(-margin + self.eps * (u[:, None] + u))).sum()

            def norm(o):
                return sum(
                    q.square().sum()
                    for q in T.autograd.grad(o, (a, v), retain_graph=True)
                ).sqrt()

            rank = rank * (norm(rob) / norm(rank).clamp_min(1e-8)).detach()
        self.trace.append(
            T.stack(
                [
                    weight.sum() ** 2 / weight.square().sum().clamp_min(1e-12),
                    (weight * (b[:, None] - b).abs()).sum(),
                    (weight > 0).sum(0).max().float(),
                    (weight > 0).sum(1).max().float(),
                ]
            ).detach()
        )
        return loss, reg + {"cond05": 0.05, "cond50": 0.5}.get(key, 0.2) * rank

    def diagnostics(self):
        out = dict(tau=float(self.tau), eps=float(self.eps))
        if self.trace:
            u = T.stack(self.trace)
            out.update(pair=u.mean(0).cpu().numpy(), maxima=u.amax(0).cpu().numpy())
        return out
