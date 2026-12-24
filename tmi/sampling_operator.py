"""Patient-level MIL with within-site Jacobian control and mask-aware pooling.

Inputs are attention logits and scalar values [batch, sites, frames].
No labels, fitted statistics or clinical offsets enter the operator.
"""
import math
import torch
from torch import nn


def _unit_max(x):
    scale = x.abs().amax(dim=(1, 2), keepdim=True)
    return x / torch.where(scale > 0, scale, torch.ones_like(scale))


def sensitivity_ratio(gradient):
    """Per-patient ||Pg||²/||g||², defined as zero at g=0.

    Rescaling first avoids underflow without an additive, scale-dependent eps.
    """
    g = _unit_max(gradient)
    local = g - g.mean(-1, keepdim=True)
    energy = g.square().sum((1, 2))
    return local.square().sum((1, 2)) / torch.where(
        energy > 0, energy, torch.ones_like(energy)
    )


def mask_covariance(frames, design):
    """Relative inclusion covariance per site, independent draws across sites.

    'site': simple random sampling of half the frames without replacement.
    'spatial': choose an equally likely base mask (alternating or any
    non-wrapping half-window), then choose it or its complement uniformly.
    Every frame has inclusion probability 1/2. These are simulated designs.
    """
    if frames < 2 or frames % 2:
        raise ValueError("Expected an even number of frames per site")
    eye = torch.eye(frames, dtype=torch.float64)
    if design == 'identity':
        return eye
    if design == 'site':
        return (frames * eye - 1) / (frames - 1)
    if design != 'spatial':
        raise ValueError(design)
    i = torch.arange(frames)
    masks = [i % 2 == 0]
    for start in range(frames // 2 + 1):
        masks.append((start <= i) & (i < start + frames // 2))
    signed = 2 * torch.stack(masks).double() - 1
    return signed.T @ signed / len(masks)


def _softmax(a):
    return a.flatten(1).softmax(1).reshape_as(a)


class SamplingPool(nn.Module):
    """Unrolled KL mirror descent, no additional learned parameters.

    Minimize KL(w || softmax(a)) + strength * w' D Sigma D w.
    D uses frame scores centered at the original MIL logit and divided by
    the largest absolute deviation. This normalization preserves the weights
    under changes of score units. D is fixed across iterations, differentiable
    through the input. Sigma has unit diagonal. For any direction h,
    h' D Sigma D h <= ||h||_1² <= sum_i h_i²/w_i on the simplex.
    Hence 1/(1+2*strength) is a safe relative smoothness step.
    """
    def __init__(self, frames=10, design='spatial', strength=1., steps=12):
        super().__init__()
        if not math.isfinite(strength) or strength < 0 or not isinstance(steps, int) or steps < 1:
            raise ValueError("Invalid strength or iteration count")
        self.strength = strength
        self.steps = steps
        self.register_buffer('sigma', mask_covariance(frames, design))

    def forward(self, a, v, diagnostics=False):
        if a.shape != v.shape or a.ndim != 3 or a.size(-1) != self.sigma.size(0):
            raise ValueError("Expected matching [batch, sites, frames] inputs")
        a, v = (x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
                for x in (a, v))
        sigma = self.sigma.to(a)
        w0 = _softmax(a)
        # Center before the mean to make constant scores exactly degenerate.
        delta = v - v[:, :1, :1]
        d = _unit_max(delta - (w0 * delta).sum((1, 2), keepdim=True))

        def cost_grad(w):
            return (2 * self.strength) * d * ((d * w) @ sigma)

        logits, w = a, w0
        eta = 1 / (1 + 2 * self.strength)
        if self.strength:
            for _ in range(self.steps):
                logits = logits + eta * (a - logits - cost_grad(w))
                w = _softmax(logits)
        z = v[:, 0, 0] + (w * delta).sum((1, 2))
        if diagnostics:
            # The simplex first-order gap upper bounds objective suboptimality.
            r = logits - a + cost_grad(w)
            gap = (w * r).sum((1, 2)) - r.amin((1, 2))
            return z, w, gap
        return z


# Opt-in names keep all existing training commands and cache names intact.
METHODS = {
    'si_fullvar': (None, True),
    'kl_identity': ('identity', False),
    'kl_site': ('site', False),
    'kl_spatial': ('spatial', False),
    'kl_spatial_si': ('spatial', True),
    'kl_shuffled': ('spatial', False),
    'global_matched': (None, False),
    'random_fullvar': (None, False),
}


class SamplingHead(nn.Module):
    """Drop-in replacement for the pooling and penalty step of native_mil.MIL."""
    def __init__(self, method, frames=10, strength=1., steps=12, beta=.1):
        super().__init__()
        design, self.si = METHODS[method]
        if beta < 0 or not math.isfinite(beta):
            raise ValueError("Invalid penalty coefficient")
        self.method = method
        self.beta = beta
        self.pool = SamplingPool(frames, design, strength, steps) if design else None
        if method == 'kl_shuffled':
            perm = torch.randperm(frames, generator=torch.Generator().manual_seed(721))
            self.pool.sigma = self.pool.sigma[perm][:, perm]

    def forward(self, a, v):
        if a.ndim != 3 or a.shape != v.shape:
            raise ValueError("Expected matching [batch, sites, frames] inputs")
        if self.pool is None:
            w = _softmax(a)
            z = (w * v).sum((1, 2))
        else:
            z = self.pool(a, v)
        reg = z.new_zeros(())
        if not self.training or not torch.is_grad_enabled():
            return z, reg
        if self.si:
            if self.pool is None:
                delta = v - v[:, :1, :1]
                g = w * (delta - (w * delta).sum((1, 2), keepdim=True))
            else:
                # Include all solver steps and D's dependence on the reference.
                g, = torch.autograd.grad(z.sum(), a, create_graph=True)
            reg = sensitivity_ratio(g).mean()
        elif self.method in ('global_matched', 'random_fullvar'):
            n = a.size(1) * a.size(2)
            q = n * w * (v - z[:, None, None])
            if self.method == 'global_matched':
                reg = q.square().mean() * ((n - a.size(1)) / (n - 1))
            else:
                perm = torch.randperm(n, device=a.device)
                reg = q.flatten(1)[:, perm].reshape_as(q).var(-1, unbiased=False).mean()
        return z, self.beta * reg


def cache_root(root, method):
    """Share versioned prediction paths between fitting and native_stats.read."""
    if method not in METHODS:
        return root
    import hashlib
    from pathlib import Path
    src = Path(__file__)
    digest = hashlib.sha256(src.read_bytes() + src.with_name('native_mil.py').read_bytes())
    return root / digest.hexdigest()[:16]
