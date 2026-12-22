import torch as t
from torch import nn


class Encoder(nn.Module):
    def __init__(self, d, ema):
        super().__init__()
        self.online = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.online.weight)
        self.register_buffer("target", t.eye(d))
        self.ema = ema

    @t.no_grad()
    def update(self):
        if self.ema:
            self.target.lerp_(self.online.weight, 0.02)

    def forward(self, x):
        return self.online(x), (x @ self.target.T if self.ema else x).detach()
