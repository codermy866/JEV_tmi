"""Post-lock diagnostic replay with separate clinical and cross-site permutation."""

from predictive_evidence import (
    Model,
    Data,
    masks,
    train,
    controls,
    SEEDS,
    R,
    t,
    np,
    centers,
    y,
    expit,
    json,
)
from predictive_report import data, OUT
from sklearn.metrics import roc_auc_score
from predictive_search import cut
import pandas as pd
from pathlib import Path
import sys

Q = Path("private/diagnostic")
Q.mkdir(exist_ok=True)


def replay(worker):
    t.backends.cuda.matmul.allow_tf32 = True
    du = masks()
    for c in centers[worker::2]:
        lock = json.loads((R / f"{c}.json").read_text())
        spec = lock["models"]["core"]
        cf = spec["config"]
        d = Data(c, "outer")
        ix = d.te
        for seed in SEEDS:
            ref = data(c, spec, seed)["z"]
            # Capture model after fitting with identical initialization and fixed duration.
            active = []

            def capture(m, inp, out):
                if not m.training:
                    active.append(m)

            hook = t.nn.modules.module.register_module_forward_hook(
                lambda m, i, o: capture(m, i, o) if isinstance(m, Model) else None
            )
            r = train(d, du, cf, seed, spec["epochs"], True)
            hook.remove()
            np.testing.assert_allclose(r["z"], ref, atol=1e-5, rtol=1e-5)
            net = active[-1]
            with t.no_grad():
                x = d.x[ix, :, :, : cf["d"]]
                b = d.b[ix]
                h, p, s = net.predict(x, b, duplicate=du[ix])
                u = net.predict.enc.online(x)
                other = net.predict.others @ u.mean(2)
                prior = net.predict.clin(b[:, None])
                t.testing.assert_close(s, other[:, :, None] + prior[:, None, None])
                m = net.predict.fixed
                weight = (
                    net.predict.kernel.masked_fill(m[4] == 0, -t.inf).softmax(-1)
                    * du[ix]
                )
                base = (weight / weight.sum(-1, True).clamp_min(1e-7)) @ u

                def predict(state):
                    p = base + net.predict.map(base + net.predict.pos + state)
                    val, _ = net.head(h - p, p, state)
                    return (b + net.pool(val)[0]).cpu().numpy()

                np.testing.assert_allclose(predict(s), ref, atol=1e-5, rtol=1e-5)
                rng = np.random.default_rng(820)
                vals = {"aligned": [ref], "oct": [], "clinical_colpo": [], "joint": []}
                for _ in range(20):
                    order = rng.permutation(len(ix))
                    k = np.empty_like(order)
                    k[order] = np.roll(order, 1)
                    vals["oct"].append(
                        predict(other[k, :, None] + prior[:, None, None])
                    )
                    vals["clinical_colpo"].append(
                        predict(other[:, :, None] + prior[k, None, None])
                    )
                    vals["joint"].append(predict(s[k]))
            # No clinical prior anywhere in the OCT-only residual probe.
            d0 = Data(c, "outer")
            d0.b.zero_()
            probe = train(
                d0,
                du,
                controls()["residual_only"],
                seed,
                lock["models"]["residual_only"]["epochs"],
                True,
            )
            vals["oct_only_residual"] = [probe["z"]]
            np.savez(Q / f"{c}_{seed}.npz", **vals)
            print(c, seed, flush=True)


def summary():
    rng = np.random.default_rng(27)
    records = []
    pair = {}
    from study import groups

    for c in centers:
        Y = y[groups == c]

        def cnt(k):
            return rng.multinomial(k, np.ones(k) / k, 2000) / k

        U, V = cnt(int(Y.sum())), cnt(int(len(Y) - Y.sum()))
        files = [np.load(Q / f"{c}_{seed}.npz") for seed in SEEDS]
        for m in files[0].files:
            p = np.concatenate([f[m] for f in files]).astype(float)
            a = p[:, Y == 1, None] - p[:, None, Y == 0]
            v = ((a > 0) + 0.5 * (a == 0)).mean(0)
            pair[c, m] = ((U @ v) * V).sum(1)
            records.append(dict(center=c, condition=m, auc=v.mean()))
    d = pd.DataFrame(records)
    d.to_csv(OUT / "state_intervention_centers.csv", index=False)
    s = d.groupby("condition").auc.mean()
    rows = []
    for m in s.index:
        lo, hi = np.percentile(
            np.mean([pair[c, "aligned"] - pair[c, m] for c in centers], 0), [2.5, 97.5]
        )
        rows.append(
            dict(
                condition=m,
                auc=s[m],
                aligned_minus_condition=s["aligned"] - s[m],
                lo=lo,
                hi=hi,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "state_intervention.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        summary()
    else:
        replay(int(sys.argv[1]))
