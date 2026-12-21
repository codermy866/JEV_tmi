from study import (
    inputs,
    fit_lr,
    ordering,
    centers,
    SEEDS,
    y,
    B,
    np,
    ProcessPoolExecutor,
)
import torch
from torch import nn

torch.set_num_threads(1)


class Bag(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.embed = nn.Sequential(nn.Linear(8, 16), nn.Tanh())
        if method == "ABMIL":
            self.attn = nn.Sequential(nn.Linear(16, 8), nn.Tanh(), nn.Linear(8, 1))
        if method == "SetAttention":
            self.mix = nn.MultiheadAttention(16, 2, batch_first=True)
        self.out = nn.Linear(16, 1)

    def forward(self, h):
        z = self.embed(h)
        if self.method == "ABMIL":
            pooled = (self.attn(z).softmax(1) * z).sum(1)
        elif self.method == "SetAttention":
            pooled = (z + self.mix(z, z, z, need_weights=False)[0]).mean(1)
        else:
            pooled = z.mean(1)
        return self.out(pooled).flatten()


def train(job):
    outer, held = job
    tr, te, x, h = inputs(outer, held)
    offset = torch.tensor(fit_lr(x, tr, np.arange(len(y))), dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)
    features = torch.tensor(h.reshape(len(y), 120, 8), dtype=torch.float32)
    outputs = {}
    for seed in SEEDS if held == "outer" else [71]:
        order = ordering(len(y), seed).transpose(0, 2, 1).reshape(len(y), 120)
        for method in ["DeepSets", "ABMIL", "SetAttention"]:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Bag(method)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
            for epoch in range(16):
                for batch in np.array_split(rng.permutation(tr), 10):
                    k = int(rng.choice(B[1:]))
                    slots = (
                        ordering(len(batch), int(rng.integers(1000000)))
                        .transpose(0, 2, 1)
                        .reshape(len(batch), 120)
                    )
                    bag = features[batch[:, None], slots[:, :k]]
                    logits = offset[batch] + model(bag)
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        logits, labels[batch]
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                if method == "ABMIL":
                    embed = model.embed(features[te])
                    attention = model.attn(embed).squeeze(-1).exp()
                    value = model.out(embed).squeeze(-1) + offset[te, None]
                    outputs[f"weight_{seed}"] = attention.numpy()
                    outputs[f"value_{seed}"] = value.numpy()
                result = [offset[te].numpy()]
                for k in B[1:]:
                    bag = features[te[:, None], order[te, :k]]
                    result.append((offset[te] + model(bag)).numpy())
                outputs[f"{method}_{seed}"] = np.stack(result)
    np.savez_compressed(f"private/mil_{outer}_{held}.npz", test=te, **outputs)
    print(outer, held, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        list(
            pool.map(
                train, [(o, h) for o in centers for h in [*centers, "outer"] if o != h]
            )
        )
