import torch as t, json
from pathlib import Path


def tests(dev):
    t.manual_seed(41)
    out = []
    for case in [
        "uniform",
        "concentrated",
        "constant",
        "random",
        "regroup",
        "reorder",
        "shift",
    ]:
        x = t.randn(120, 8, dtype=t.double, device=dev)
        u = t.randn(8, 2, dtype=t.double, device=dev, requires_grad=True)
        a, v = (x @ u).T
        if case == "uniform":
            a = a - a.detach()
        if case == "concentrated":
            a = a * 30
        if case == "constant":
            v = v - v.detach() + 1
        if case == "regroup":
            j = t.randperm(120)
            a, v = a[j], v[j]

        def score(h):
            return h.softmax(0) @ v

        w = a.softmax(0)
        z = score(a)
        g = t.autograd.grad(z, a, create_graph=True)[0]
        h = w * (v - z)
        fd = (
            (a + 1e-5 * t.eye(120, device=dev, dtype=t.double)).softmax(1) @ v
            - (a - 1e-5 * t.eye(120, device=dev, dtype=t.double)).softmax(1) @ v
        ) / 2e-5
        P = t.kron(
            t.eye(12, dtype=t.double, device=dev),
            t.eye(10, dtype=t.double, device=dev) - 0.1,
        )
        reg = (120 * h).reshape(12, 10).var(1, unbiased=False).mean()
        jac = 120 * (P @ g).square().sum()
        grad = [t.autograd.grad(f, u, retain_graph=True)[0] for f in (reg, jac)]
        ix = (t.rand(12, 10).argsort(1) + 10 * t.arange(12)[:, None]).flatten()
        t.testing.assert_close(score(a + 123), z)
        t.testing.assert_close(
            (120 * h[ix]).view(12, 10).var(1, unbiased=False).mean(), reg
        )
        errors = [
            float(e.detach().abs().max())
            for e in (g - h, fd - h, reg - jac, grad[0] - grad[1])
        ]
        assert max(errors) < 1e-7, errors
        out.append(
            dict(
                case=case,
                analytic=errors[0],
                finite_difference=errors[1],
                identity=errors[2],
                parameter_gradient=errors[3],
            )
        )
    return out


if __name__ == "__main__":
    Path("results/structured").mkdir(parents=True, exist_ok=True)
    Path("results/structured/math_unit_tests.json").write_text(
        json.dumps({k: tests(k) for k in ["cpu", "cuda"]}, indent=2)
    )
    print("PASS")
