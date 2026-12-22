"""Target-indexed matrices. No adjacency across sites."""

import torch as t


def masks(mode, device, random=False):
    i = t.arange(10, device=device)
    j = i[None, :]
    r = i[:, None]
    vis = j != r
    if mode == "block":
        length = t.randint(2, 5, (10, 1), device=device) if random else 2 + r % 3
        left = (r - length // 2).clamp_min(0).minimum(10 - length)
        vis = (j < left) | (j >= left + length)
    if mode == "sparse":
        pattern = (
            t.rand(10, 10, device=device) if random else ((j * 3 + r * 7) % 11) / 11
        )
        vis = vis & (pattern < 0.4)
        vis = vis | (j == (r + 5) % 10)
    dist = (j - r).abs().float()

    def norm(w):
        return w.float() / w.float().sum(-1, True).clamp_min(1)

    l = (dist + 100 * (~(vis & (j < r)))).argmin(-1, True)
    h = (dist + 100 * (~(vis & (j > r)))).argmin(-1, True)
    a = (j == l) & vis & (j < r)
    b = (j == h) & vis & (j > r)
    interp = norm((a | b).float() / dist.clamp_min(1))
    return t.stack([norm(vis), interp, norm(a), norm(b), vis.float()])
