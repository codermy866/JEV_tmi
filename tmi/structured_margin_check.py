"""Sharpness of the local bound on cached, real source-validation scores, no new model fit."""

from structured_screen import inner, get, P, D, centers, groups, y, pd, np
from scipy.special import softmax


def check():
    rows = []
    for c in centers:
        for h in inner(c):
            f = get(c, h, "fv50", 17)
            ix = f["ids"]
            a = f["a"].reshape(len(ix), 120).astype(float)
            v = f["v"].reshape(a.shape).astype(float)
            ref = np.load(P / f"{c}_{h}_reference.npz")
            S = 0.8 * ref["S"] + 0.2 * np.eye(120)
            tr = (groups != c) & (groups != h)
            eps = np.median(np.linalg.norm(ref["delta"][tr], axis=1))
            w = softmax(a, 1)
            z = (w * v).sum(1)
            g = w * (v - z[:, None])

            def proj(q):
                r = q.reshape(-1, 12, 10)
                return (r - r.mean(2, keepdims=True)).reshape(-1, 120)

            g = proj(g)
            u = np.sqrt(((g @ S) * g).sum(1))
            direction = proj(g @ S / u[:, None].clip(1e-15)) * (1 - 2 * y[ix, None])
            np.testing.assert_allclose(
                (direction * g).sum(1), (1 - 2 * y[ix]) * u, atol=1e-9
            )
            pos = y[ix] == 1

            def margin(q):
                return q[pos, None] - q[None, ~pos]

            base = margin(z + f["prior"])
            slope = u[pos, None] + u[None, ~pos]
            for k in [0.001, 0.1, 1]:
                val = (softmax(a + k * eps * direction, axis=1) * v).sum(1)
                true = margin(val + f["prior"])
                approx = base - k * eps * slope
                rows.append(
                    dict(
                        outer=c,
                        held=h,
                        scale=k,
                        epsilon=eps,
                        actual_change=abs(true - base).mean(),
                        linear_error=abs(true - approx).mean(),
                        flip=((true >= 0) != (base >= 0)).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(D / "source_margin_check.csv", index=False)


if __name__ == "__main__":
    check()
