"""Budget-matched small-width adaptations of the two vendor implementations."""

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
    groups,
    pd,
    expit,
    cin3,
    unique,
)
from benchmark import stage
from metrics import stats, auc
import sys
import torch
from torch import nn

torch.set_num_threads(1)
sys.path.insert(0, str(stage(201) / "vendor/RRT-MIL"))
from modules.rrt import RRTMIL
from modules.transmil import TransMIL, TransLayer, PPEG, initialize_weights


class SmallTrans(TransMIL):
    def __init__(self):
        nn.Module.__init__(self)
        self.pos_layer = PPEG(dim=32)
        self._fc1 = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Dropout(0.25))
        self.cls_token = nn.Parameter(torch.randn(1, 1, 32) * 1e-6)
        self.layer1 = TransLayer(dim=32)
        self.layer2 = TransLayer(dim=32)
        self.norm = nn.LayerNorm(32)
        self._fc2 = nn.Linear(32, 1)
        self.apply(initialize_weights)


def build(name):
    if name == "TransMIL":
        return SmallTrans()
    model = RRTMIL(
        input_dim=8,
        mlp_dim=32,
        n_classes=1,
        region_num=2,
        n_layers=2,
        n_heads=4,
        trans_dim=8,
        epeg=True,
        epeg_k=5,
        crmsa_k=3,
    )
    model.online_encoder.cr_msa.attn.region_num = 2
    model.patch_to_emb[0] = nn.Linear(8, 32)
    return model


def train(job):
    outer, held, seed, name = job
    tr, te, x, h = inputs(outer, held)
    offset = torch.tensor(fit_lr(x, tr, np.arange(len(y))), dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)
    features = torch.tensor(h.reshape(len(y), 120, 8), dtype=torch.float32)
    order = ordering(len(y), seed).transpose(0, 2, 1).reshape(len(y), 120)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(name)
    # Vendor cross-region attention and pseudo-inverse use global reductions.
    # Keep each bag isolated even when vectorizing multiple patients.
    predict = torch.vmap(lambda a: model(a.unsqueeze(0)), randomness="different")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.03)
    for epoch in range(16):
        for batch in np.array_split(rng.permutation(tr), 10):
            k = int(rng.choice(B[1:]))
            slots = (
                ordering(len(batch), int(rng.integers(1000000)))
                .transpose(0, 2, 1)
                .reshape(len(batch), 120)
            )
            bag = features[batch[:, None], slots[:, :k]]
            logits = offset[batch] + predict(bag).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[batch])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.no_grad():
        result = [offset[te].numpy()]
        for k in B[1:]:
            bag = features[te[:, None], order[te, :k]]
            torch.testing.assert_close(
                predict(bag[:2]).flatten(),
                torch.cat([model(bag[i : i + 1]) for i in range(2)]).flatten(),
                atol=1e-4,
                rtol=1e-4,
            )
            result.append((offset[te] + predict(bag).flatten()).numpy())
    z = np.stack(result)
    assert np.isfinite(z).all()
    np.save(f"private/{name}_{outer}_{held}_{seed}.npy", z)
    print(*job, flush=True)


def evaluate():
    records = []
    for name in ["RRTMIL", "TransMIL"]:
        for seed in SEEDS:
            z = np.zeros((len(B), len(y)))
            cut = np.zeros_like(z)
            for outer in centers:
                positive = []
                for held in centers[centers != outer]:
                    src = np.load(f"private/{name}_{outer}_{held}_71.npy")
                    positive.append(src[:, y[groups == held] == 1])
                z[:, groups == outer] = np.load(
                    f"private/{name}_{outer}_outer_{seed}.npy"
                )
                cut[:, groups == outer] = np.quantile(
                    np.hstack(positive), 0.05, axis=1, method="lower"
                )[:, None]
            for j, k in enumerate(B):
                for c, ix in [
                    ("pooled", np.ones(len(y), bool)),
                    ("unique", unique),
                    *[(g, groups == g) for g in centers],
                ]:
                    p = expit(z[j])
                    row = stats(y[ix], p[ix], cin3[ix], z[j, ix] >= cut[j, ix])
                    row["macro_auc"] = np.mean(
                        [
                            auc(y[m], p[m])
                            for m in [ix & (groups == g) for g in centers]
                            if m.any()
                        ]
                    )
                    records.append(
                        dict(model=name, seed=seed, budget=k, center=c, **row)
                    )
    df = pd.DataFrame(records)
    df.to_csv("advanced_runs.csv", index=False)
    df.groupby(["model", "budget", "center"]).mean(numeric_only=True).drop(
        columns="seed"
    ).to_csv("advanced.csv")


if __name__ == "__main__":
    jobs = [
        (o, h, s, m)
        for h in ["outer", *centers]
        for o in centers
        if h != o
        for s in (SEEDS if h == "outer" else [71])
        for m in ["RRTMIL", "TransMIL"]
    ]
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(train, jobs))
    evaluate()
