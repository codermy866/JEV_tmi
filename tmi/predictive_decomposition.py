import torch as t
from torch import nn
from predictive_encoder import Encoder
from context_masking import masks


class Predict(nn.Module):
    def __init__(self, d, config):
        super().__init__()
        self.cfg = config
        self.enc = Encoder(d, config["train"] == "ema")
        self.map = nn.Sequential(
            nn.Linear(d, 48), nn.GELU(), nn.Dropout(config["drop"]), nn.Linear(48, d)
        )
        self.pos = nn.Parameter(t.zeros(10, d))
        self.kernel = nn.Parameter(
            -t.abs(t.arange(10)[:, None] - t.arange(10)[None]).float()
        )
        self.clin = nn.Linear(1, d, bias=False)
        self.register_buffer("others", (1 - t.eye(12)) / 11)
        self.register_buffer("fixed", masks(config["mask"], "cpu"))

    def forward(self, x, b, swap=False, duplicate=None):
        m = masks(self.cfg["mask"], x.device, True) if self.training else self.fixed
        kind = self.cfg["predict"]
        u, h = self.enc(x)
        # context pools 11 other sites. b contains clinical + only_k, never the target OCT.
        state = (self.others @ u.mean(2))[:, :, None] + self.clin(b[:, None])[
            :, None, None
        ]
        if swap:
            state = state.roll(1, 0)

        def use(w, x):
            if duplicate is None:
                return w @ x
            w = w * duplicate
            return (w / w.sum(-1, True).clamp_min(1e-7)) @ x

        if kind == "mean":
            pred = use(m[0], x)
        elif kind == "linear":
            pred = use(m[1], x)
        elif kind == "conv":
            w = self.kernel[5].view(1, 10).expand(10, 10)
            i = t.arange(10, device=x.device)
            w = w.gather(1, (i[None] - i[:, None] + 5).clamp(0, 9))
            pred = use(w.masked_fill(m[4] == 0, -t.inf).softmax(-1), u)
        elif kind == "masked":
            pred = self.map(use(m[0], u) + self.pos)
        else:
            base = use(self.kernel.masked_fill(m[4] == 0, -t.inf).softmax(-1), u)
            pred = base + self.map(
                base + self.pos + (state if kind == "patient" else 0)
            )
        if kind != "patient":
            state = state * 0
        return h, pred, state
