"""Source-only sensitivity ablation. Re-estimate covariance with a changing shared readout."""

from structured_base import (
    T,
    F,
    Net,
    fit,
    device,
    loadX,
    split,
    centers,
    np,
    REF,
    D,
    pd,
)
from structured_screen import inner, metrics
from structured_objectives import signal


class Joint:
    def __init__(self, data, views):
        self.data = data
        tr = data[0]
        sd, mu = T.std_mean(views[tr, :, 0], dim=(0, 1))
        self.views = ((views - mu) / sd.clamp_min(1e-5)).clamp(-6, 6)
        self.eye = T.eye(120, device="cuda")
        self.S = self.eye.clone()

    def make(self, key):
        self.net = Net(5120).cuda()
        self.adapter = T.nn.Linear(128, 256).cuda()
        self.opt = T.optim.AdamW(
            self.adapter.parameters(), lr=0.00012, weight_decay=0.02, fused=True
        )
        return self.net

    def objective(self, key, ix, w, v, z, Y, a, ep):
        b = self.data[4][ix]
        loss = F.binary_cross_entropy_with_logits(b + z, Y[ix])
        # Map the paired visual tokens to the current model's projected feature coordinates.
        # Fit the bridge by regression to a detached main projection, separate from the task loss.
        with T.no_grad():
            target = self.net.proj[0](self.data[2][ix]).view(len(ix), 120, 256)
        x = self.views[ix]
        self.opt.zero_grad(set_to_none=True)
        F.mse_loss(self.adapter(x[:, :, 0]), target).backward()
        self.opt.step()
        with T.no_grad():
            h = F.gelu(self.net.proj[1](self.adapter(x)))
            scores = self.net.att(h).squeeze(-1)
            e = scores[:, :, 1] - scores[:, :, 0]
            e = e - e.mean(0)
            gram = e.T @ e
            if len(ix) > 1:
                self.S.lerp_(
                    0.8 * 120 * gram / gram.trace().clamp_min(1e-10) + 0.2 * self.eye,
                    0.05,
                )
        g = signal(w, v, z)
        return loss, 60 * ((g @ self.S) * g).sum(1).mean()

    def diagnostics(self):
        return dict(bridge_params=sum(q.numel() for q in self.adapter.parameters()))


if __name__ == "__main__":
    device()
    views = np.empty((984, 120, 2, 128), dtype="f")
    for i in range(984):
        with np.load(REF / f"{i}.npz") as f:
            views[i] = f["x"][:, 6:8].astype("f").mean(2)
    views = T.tensor(views, device="cuda")
    X = loadX()
    rows = []
    for c in centers:
        for h in inner(c):
            data = split(X, c, h)
            fit(data, c, h, "joint", 17, Joint(data, views))
            rows.append(metrics(c, h, "joint", 17))
            del data
    pd.DataFrame(rows).to_csv(D / "joint_covariance.csv", index=False)
